"""
Evaluate a trained Synapse model on the test set.

Generates everything you need for the research paper:
  - Confusion matrix (with default 0.5 threshold AND best-F1 threshold)
  - ROC curve (saved as PNG)
  - Training curves: loss + AUC over epochs
  - All metrics in metrics.json: AUC, accuracy, precision, recall (sensitivity),
    specificity, F1, plus raw TP/FP/TN/FN counts

Usage:
    py src/evaluate.py \\
        --ckpt checkpoints/size40k_ep50/size40k_ep50_best.pt \\
        --out results/size40k_ep50/eval
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ICHDataset
from model import build_model, get_normalization


@torch.no_grad()
def predict(model, loader, device):
    """Run model on the test loader, return (true labels, predicted probabilities)."""
    model.eval()
    ys, ps = [], []
    for batch in tqdm(loader, desc="Predicting"):
        x = batch["image"].to(device)
        ps.append(torch.sigmoid(model(x)).cpu().float().numpy().ravel())
        ys.append(batch["label"].numpy().ravel())
    return np.concatenate(ys), np.concatenate(ps)


def all_metrics(y_true, y_prob, threshold=0.5):
    """Compute every metric we want at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp + 1e-9)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "true_positive": int(tp), "false_positive": int(fp),
        "true_negative": int(tn), "false_negative": int(fn),
        "threshold": float(threshold),
    }


def plot_confusion(y_true, y_prob, threshold, save_path):
    """Save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, (y_prob >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No ICH", "ICH"],
                yticklabels=["No ICH", "ICH"], ax=ax, cbar=False)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth")
    ax.set_title(f"Confusion Matrix (threshold={threshold:.2f})")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc(y_true, y_prob, save_path):
    """Save the ROC curve with AUC printed."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color="gray", alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_history(history_path, save_path):
    """Plot training/validation loss and AUC over epochs."""
    h = json.loads(Path(history_path).read_text())
    epochs = [r["epoch"] + 1 for r in h]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, [r["train_loss"] for r in h], label="Train")
    axes[0].plot(epochs, [r["val_loss"] for r in h], label="Validation")
    axes[0].set_title("Loss"); axes[0].legend()
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("BCE Loss")
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, [r["train_auc"] for r in h], label="Train")
    axes[1].plot(epochs, [r["val_auc"] for r in h], label="Validation")
    axes[1].set_title("AUC")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("ROC AUC")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/processed/metadata.csv")
    ap.add_argument("--img_dir", default="data/processed/images")
    ap.add_argument("--ckpt", required=True, help="Path to a *_best.pt checkpoint.")
    ap.add_argument("--backbone", default="mnv4_small")
    ap.add_argument("--out", required=True, help="Output folder for plots + metrics.")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--no_clahe", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    mean, std, img_size = get_normalization(args.backbone)
    ds = ICHDataset(
        args.csv, args.img_dir, args.split,
        img_size, mean, std,
        use_clahe_gate=not args.no_clahe, train=False,
    )
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=4)

    model = build_model(args.backbone, num_classes=1, pretrained=False).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])

    print(f"Loaded checkpoint from epoch {state.get('epoch', '?')}, "
          f"best val AUC during training: {state.get('best_auc', 0):.4f}")

    y_true, y_prob = predict(model, dl, device)

    # Find the threshold that maximizes F1
    thresholds = np.linspace(0.05, 0.95, 19)
    f1_scores = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in thresholds]
    best_threshold = float(thresholds[int(np.argmax(f1_scores))])

    metrics_default = all_metrics(y_true, y_prob, threshold=0.5)
    metrics_best_f1 = all_metrics(y_true, y_prob, threshold=best_threshold)

    plot_confusion(y_true, y_prob, 0.5, out / "confusion_threshold_050.png")
    plot_confusion(y_true, y_prob, best_threshold, out / "confusion_threshold_bestF1.png")
    plot_roc(y_true, y_prob, out / "roc_curve.png")

    # Try to plot training curves if history.json exists
    history_path = Path(args.ckpt).parent.parent.parent / Path(args.ckpt).parent.name
    history_json = Path(args.ckpt).parent.parent.parent / "results" / Path(args.ckpt).stem.replace("_best", "") / "history.json"
    # Fallback: search for it
    if not history_json.exists():
        for cand in Path("results").rglob("history.json"):
            history_json = cand
            break
    if history_json and history_json.exists():
        plot_history(history_json, out / "training_curves.png")
        print(f"  Training curves saved to {out / 'training_curves.png'}")

    # Save the metrics JSON (paste this into your paper)
    payload = {
        "checkpoint": str(args.ckpt),
        "split": args.split,
        "n_samples": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "n_negative": int((y_true == 0).sum()),
        "metrics_threshold_0.5": metrics_default,
        f"metrics_threshold_{best_threshold:.2f}_best_F1": metrics_best_f1,
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2))

    print(f"\n{'='*60}")
    print(f"Evaluation complete!")
    print(f"  AUC:         {metrics_default['auc']:.4f}")
    print(f"  Accuracy:    {metrics_default['accuracy']:.4f} (at threshold 0.5)")
    print(f"  Sensitivity: {metrics_default['recall_sensitivity']:.4f}")
    print(f"  Specificity: {metrics_default['specificity']:.4f}")
    print(f"  F1:          {metrics_default['f1']:.4f}")
    print(f"\n  Plots saved to: {out}")
    print(f"  Metrics JSON:   {out / 'metrics.json'}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()