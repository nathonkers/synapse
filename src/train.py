import argparse
import json
import os
import random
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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def save_checkpoint(state, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def make_optimizer(params, name, lr, wd):
    """Create optimizer by name (for ablation: adamw vs sgd)."""
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9,
                               weight_decay=wd, nesterov=True)
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def run_one_epoch(model, loader, criterion, optimizer, scaler, device, train, desc=""):
    model.train(train)
    losses, all_y, all_p = [], [], []
    pbar = tqdm(loader, desc=desc, leave=False)
    for batch in pbar:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True).unsqueeze(1)

        use_amp = scaler is not None and scaler.is_enabled()
        with autocast(enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)

        if train:
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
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
                    help="Maximum epochs (early stopping may end sooner).")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--backbone", default="mnv4_small")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="Dropout rate before classifier head.")
    ap.add_argument("--optimizer", default="adamw", choices=["adamw", "sgd"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--patience", type=int, default=0,
                    help="Early stopping patience on val_auc (0 = disabled).")
    ap.add_argument("--max_samples", type=int, default=None,
                    help="Use only the first N samples (for size study).")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--no_clahe", action="store_true")
    ap.add_argument("--clahe_all", action="store_true",
                    help="ABLATION: apply CLAHE to ALL images (bypass the gate). "
                         "Use this for Model B; do NOT also pass --no_clahe.")
    ap.add_argument("--he_all", action="store_true",
                    help="Model HE: HE global pada SEMUA citra, pengganti --clahe_all.")
    args = ap.parse_args()
    if args.he_all and (args.clahe_all or not args.no_clahe):
        ap.error("--he_all harus dipakai dengan --no_clahe dan tanpa --clahe_all")

    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    mean, std, img_size = get_normalization(args.backbone)
    print(f"Backbone: {args.backbone}, input size: {img_size}x{img_size}")

    print("\nBuilding datasets...")
    common = dict(
        csv_path=args.csv, image_dir=args.img_dir,
        img_size=img_size, mean=mean, std=std,
        use_clahe_gate=(not args.no_clahe) and (not args.clahe_all),
        clahe_all=args.clahe_all, he_all=args.he_all,
    )
    train_ds = ICHDataset(split="train", train=True, **common)
    val_ds = ICHDataset(split="val", train=False, **common)

    # Size study: limit samples if requested
    if args.max_samples is not None:
        n_train_keep = int(args.max_samples * 0.7)
        n_val_keep = int(args.max_samples * 0.15)
        train_ds.df = train_ds.df.sample(
            n=min(n_train_keep, len(train_ds.df)), random_state=42).reset_index(drop=True)
        val_ds.df = val_ds.df.sample(
            n=min(n_val_keep, len(val_ds.df)), random_state=42).reset_index(drop=True)
        print(f"\n[Size study] Limited to {args.max_samples} total samples: "
              f"train={len(train_ds.df)}, val={len(val_ds.df)}")

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, pin_memory=True, drop_last=True,
                          persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0)

    print("\nBuilding model...")
    model = build_model(args.backbone, num_classes=1, pretrained=True,
                        drop_rate=args.dropout).to(device)
    freeze_backbone(model, freeze=True)

    n_pos = (train_ds.df.label == 1).sum()
    n_neg = (train_ds.df.label == 0).sum()
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    print(f"Class balance: {n_pos} pos / {n_neg} neg, pos_weight={pos_weight.item():.3f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = make_optimizer(
        filter(lambda p: p.requires_grad, model.parameters()),
        args.optimizer, args.lr, args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=not args.no_amp)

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
        print(f"  Resumed at epoch {start_epoch}, best_auc: {best_auc:.4f}")

    out_root = Path(f"results/{args.tag}")
    ckpt_dir = Path(f"checkpoints/{args.tag}")
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(out_root / "tb")

    history = []
    history_path = out_root / "history.json"
    if history_path.exists() and start_epoch > 0:
        history = json.loads(history_path.read_text())

    if args.he_all:
        clahe_mode = "OFF, HE global on ALL images (Model HE)"
    elif args.clahe_all:
        clahe_mode = "ALL images (ablation)"
    elif not args.no_clahe:
        clahe_mode = "gate (low-quality only)"
    else:
        clahe_mode = "OFF (no CLAHE)"

    print(f"\n{'='*60}")
    print(f"Starting training: {args.tag}")
    print(f"  Backbone: {args.backbone}  Optimizer: {args.optimizer}")
    print(f"  Max epochs: {args.epochs}  Patience: {args.patience}")
    print(f"  Batch: {args.batch}  LR: {args.lr}  WD: {args.wd}  Dropout: {args.dropout}")
    print(f"  CLAHE mode: {clahe_mode}")
    print(f"{'='*60}\n")

    patience_counter = 0
    t_start = time.time()
    for ep in range(start_epoch, args.epochs):
        if ep == args.warmup:
            freeze_backbone(model, freeze=False)
            optimizer = make_optimizer(model.parameters(), args.optimizer,
                                       args.lr * 0.3, args.wd)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - ep), eta_min=1e-6)
            print(f"[Epoch {ep}] Unfroze backbone, LR -> {args.lr * 0.3:.2e}")

        tr = run_one_epoch(model, train_dl, criterion, optimizer, scaler,
                           device, train=True, desc=f"train {ep+1}/{args.epochs}")
        with torch.no_grad():
            va = run_one_epoch(model, val_dl, criterion, None, None,
                               device, train=False, desc=f"val   {ep+1}/{args.epochs}")
        scheduler.step()

        for k, v in tr.items():
            writer.add_scalar(f"train/{k}", v, ep)
        for k, v in va.items():
            writer.add_scalar(f"val/{k}", v, ep)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], ep)

        rec = {"epoch": ep, "train_loss": tr["loss"], "train_auc": tr["auc"],
               "val_loss": va["loss"], "val_auc": va["auc"],
               "lr": optimizer.param_groups[0]["lr"]}
        history.append(rec)
        history_path.write_text(json.dumps(history, indent=2))

        elapsed = (time.time() - t_start) / 60
        print(f"epoch {ep+1:3d}/{args.epochs}  "
              f"train_loss={tr['loss']:.4f} train_auc={tr['auc']:.4f}  "
              f"val_loss={va['loss']:.4f} val_auc={va['auc']:.4f}  "
              f"({elapsed:.1f} min total)")

        state = {"epoch": ep, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict() if scaler else None,
                 "best_auc": best_auc, "args": vars(args)}
        save_checkpoint(state, ckpt_dir / f"{args.tag}_last.pt")

        if va["auc"] > best_auc:
            best_auc = va["auc"]
            state["best_auc"] = best_auc
            save_checkpoint(state, ckpt_dir / f"{args.tag}_best.pt")
            print(f"  -> New best AUC: {best_auc:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1

        if args.patience > 0 and patience_counter >= args.patience:
            print(f"\n[Early stopping] No val_auc improvement for "
                  f"{args.patience} epochs. Stopping at epoch {ep+1}.")
            break

    elapsed = (time.time() - t_start) / 60
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"  Total time: {elapsed:.1f} minutes ({elapsed/60:.1f} hours)")
    print(f"  Best validation AUC: {best_auc:.4f}")
    print(f"  Best checkpoint: {ckpt_dir / f'{args.tag}_best.pt'}")
    print(f"{'='*60}")
    writer.close()


if __name__ == "__main__":
    main()