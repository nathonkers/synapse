"""
Master training script for the Synapse ICH detection model.

Usage examples (run AFTER the dataset is built):

    py src/train.py --epochs 10  --tag size40k_ep10
    py src/train.py --epochs 50  --tag size40k_ep50
    py src/train.py --epochs 250 --tag size40k_ep250
    py src/train.py --epochs 300 --tag size40k_ep300

Resume a crashed run:
    py src/train.py --epochs 300 --tag size40k_ep300 \\
        --resume checkpoints/size40k_ep300/size40k_ep300_last.pt

What this script does:
  1. Loads your balanced PNG dataset
  2. Creates a MobileNetV4 model (pretrained on ImageNet)
  3. Warm-up: trains only the head for 3 epochs (frozen backbone)
  4. Fine-tune: unfreezes everything and trains with a cosine LR schedule
  5. Saves best model (by validation AUC) and latest checkpoint each epoch
  6. Logs everything to TensorBoard + history.json for later plotting
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import ICHDataset
from model import build_model, freeze_backbone, get_normalization


def set_seed(seed=42):
    """Make the run reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def save_checkpoint(state, path):
    """Save a checkpoint dict to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def run_one_epoch(model, loader, criterion, optimizer, scaler, device, train, desc=""):
    """Run one full epoch (train or validation). Returns dict with loss + AUC."""
    model.train(train)
    losses, all_y, all_p = [], [], []

    pbar = tqdm(loader, desc=desc, leave=False)
    for batch in pbar:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True).unsqueeze(1)

        with autocast(enabled=scaler is not None):
            logits = model(x)
            loss = criterion(logits, y)

        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        losses.append(loss.item())
        all_y.append(y.detach().cpu().numpy())
        all_p.append(torch.sigmoid(logits.detach()).cpu().float().numpy())
        pbar.set_postfix(loss=f"{np.mean(losses):.4f}")

    y_true = np.concatenate(all_y).ravel()
    y_prob = np.concatenate(all_p).ravel()
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    return {"loss": float(np.mean(losses)), "auc": float(auc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/processed/metadata.csv")
    ap.add_argument("--img_dir", default="data/processed/images")
    ap.add_argument("--epochs", type=int, required=True,
                    choices=[4, 10, 50, 250, 300, 700])
    ap.add_argument("--tag", required=True,
                    help="Run name (used to organize checkpoints/results).")
    ap.add_argument("--backbone", default="mnv4_small")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4,
                    help="Weight decay (L2 regularization).")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=3,
                    help="Epochs with backbone frozen at the start.")
    ap.add_argument("--resume", default=None,
                    help="Path to a *_last.pt to resume from.")
    ap.add_argument("--no_amp", action="store_true",
                    help="Disable mixed precision (AMP).")
    ap.add_argument("--no_clahe", action="store_true",
                    help="Disable the quality gate + CLAHE pipeline (ablation).")
    ap.add_argument("--max_samples", type=int, default=None,
                    help="Use only the first N samples from train+val (for size study).")                
    args = ap.parse_args()

    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cpu":
        print("WARNING: CUDA not available — training will be ~50x slower.")

    # Get normalization values for the chosen backbone
    mean, std, img_size = get_normalization(args.backbone)
    print(f"Backbone: {args.backbone}, input size: {img_size}x{img_size}")

    # Build datasets
    print("\nBuilding datasets...")
    common = dict(
        csv_path=args.csv,
        image_dir=args.img_dir,
        img_size=img_size,
        mean=mean,
        std=std,
        use_clahe_gate=not args.no_clahe,
    )
    train_ds = ICHDataset(split="train", train=True,  **common)
    val_ds   = ICHDataset(split="val",   train=False, **common)

    # If max_samples is set, slice both datasets proportionally (for size study)
    if args.max_samples is not None:
        # The split is 70/15 train/val, so val gets max_samples * 0.15/0.7
        n_train_keep = int(args.max_samples * 0.7)
        n_val_keep = int(args.max_samples * 0.15)
        train_ds.df = train_ds.df.sample(n=min(n_train_keep, len(train_ds.df)),
                                         random_state=42).reset_index(drop=True)
        val_ds.df = val_ds.df.sample(n=min(n_val_keep, len(val_ds.df)),
                                     random_state=42).reset_index(drop=True)
        print(f"\n[Size study] Limited to {args.max_samples} total samples: "
              f"train={len(train_ds.df)}, val={len(val_ds.df)}")

    train_dl = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True,
        persistent_workers=args.workers > 0,
    )
    val_dl = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    # Build model + optimizer
    print("\nBuilding model...")
    model = build_model(args.backbone, num_classes=1, pretrained=True).to(device)
    freeze_backbone(model, freeze=True)  # warm-up: head only

    # Loss with class weighting (in case data isn't perfectly balanced)
    n_pos = (train_ds.df.label == 1).sum()
    n_neg = (train_ds.df.label == 0).sum()
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    print(f"Class balance: {n_pos} pos / {n_neg} neg, pos_weight={pos_weight.item():.3f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.wd,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6,
    )
    scaler = GradScaler(enabled=not args.no_amp)

    # Resume from checkpoint if requested
    start_epoch, best_auc = 0, 0.0
    if args.resume and os.path.exists(args.resume):
        print(f"\nResuming from {args.resume}...")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if ckpt.get("scaler") and scaler is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_auc = ckpt.get("best_auc", 0.0)
        print(f"  Resumed at epoch {start_epoch}, best_auc so far: {best_auc:.4f}")

    # Set up output folders
    out_root = Path(f"results/{args.tag}")
    ckpt_dir = Path(f"checkpoints/{args.tag}")
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(out_root / "tb")

    history = []
    history_path = out_root / "history.json"
    if history_path.exists() and start_epoch > 0:
        history = json.loads(history_path.read_text())

    print(f"\n{'='*60}")
    print(f"Starting training: {args.tag}")
    print(f"  Epochs: {args.epochs} (starting from {start_epoch})")
    print(f"  Batch size: {args.batch}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Mixed precision: {not args.no_amp}")
    print(f"  CLAHE pipeline: {not args.no_clahe}")
    print(f"{'='*60}\n")

    t_start = time.time()
    for ep in range(start_epoch, args.epochs):
        # Unfreeze the backbone after warm-up
        if ep == args.warmup:
            freeze_backbone(model, freeze=False)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.lr * 0.3,  # lower LR for fine-tuning
                weight_decay=args.wd,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - ep), eta_min=1e-6,
            )
            print(f"[Epoch {ep}] Unfroze backbone, LR -> {args.lr * 0.3:.2e}")

        tr = run_one_epoch(model, train_dl, criterion, optimizer, scaler,
                           device, train=True, desc=f"train {ep+1}/{args.epochs}")
        with torch.no_grad():
            va = run_one_epoch(model, val_dl, criterion, None, None,
                               device, train=False, desc=f"val   {ep+1}/{args.epochs}")
        scheduler.step()

        # Log to TensorBoard
        for k, v in tr.items():
            writer.add_scalar(f"train/{k}", v, ep)
        for k, v in va.items():
            writer.add_scalar(f"val/{k}", v, ep)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], ep)

        # Save history
        rec = {
            "epoch": ep,
            "train_loss": tr["loss"], "train_auc": tr["auc"],
            "val_loss": va["loss"], "val_auc": va["auc"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(rec)
        history_path.write_text(json.dumps(history, indent=2))

        elapsed = (time.time() - t_start) / 60
        print(f"epoch {ep+1:3d}/{args.epochs}  "
              f"train_loss={tr['loss']:.4f} train_auc={tr['auc']:.4f}  "
              f"val_loss={va['loss']:.4f} val_auc={va['auc']:.4f}  "
              f"({elapsed:.1f} min total)")

        # Save checkpoints
        state = {
            "epoch": ep,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler else None,
            "best_auc": best_auc,
            "args": vars(args),
        }
        save_checkpoint(state, ckpt_dir / f"{args.tag}_last.pt")
        if va["auc"] > best_auc:
            best_auc = va["auc"]
            state["best_auc"] = best_auc
            save_checkpoint(state, ckpt_dir / f"{args.tag}_best.pt")
            print(f"  -> New best AUC: {best_auc:.4f}")

    elapsed = (time.time() - t_start) / 60
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"  Total time: {elapsed:.1f} minutes ({elapsed/60:.1f} hours)")
    print(f"  Best validation AUC: {best_auc:.4f}")
    print(f"  Best checkpoint: {ckpt_dir / f'{args.tag}_best.pt'}")
    print(f"  History: {history_path}")
    print(f"{'='*60}")
    writer.close()


if __name__ == "__main__":
    main()