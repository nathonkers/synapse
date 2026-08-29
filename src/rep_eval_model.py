"""
rep_eval_model.py - Evaluate detection metrics on the representative subset.

This script reuses the same model inference path as src/eval_ablation.py,
but runs on a small subset CSV to produce paper-ready confusion matrix and
AUC metrics for the same representative images.

Example:
    py src/rep_eval_model.py \
        --subset results/representative/rsna_40/rsna_40_subset.csv \
        --img_dir data/external_rsna/images \
        --ckpt checkpoints/hybrid_large_384_clahe/hybrid_large_384_clahe_best.pt \
        --backbone mnv4_hybrid_large \
        --clahe_mode all \
        --tag model_rsna_40 \
        --out results/representative/rsna_40/model
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from dataset import ICHDataset
from model import build_model, get_normalization


def all_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float((y_pred == y_true).mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp + 1e-9)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "threshold": float(threshold),
    }


def plot_confusion(y_true, y_prob, threshold, save_path):
    cm = confusion_matrix(y_true, (y_prob >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["No ICH", "ICH"], yticklabels=["No ICH", "ICH"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(f"Confusion Matrix (thr={threshold:.2f})")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc(y_true, y_prob, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color="gray", alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_threshold_metrics(y_true, y_prob, save_path):
    thresholds = np.linspace(0.05, 0.95, 19)
    sens = []
    spec = []
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        sens.append(tp / (tp + fn + 1e-9))
        spec.append(tn / (tn + fp + 1e-9))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(thresholds, sens, label="Sensitivity", marker="o")
    ax.plot(thresholds, spec, label="Specificity", marker="o")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Value")
    ax.set_title("Sensitivity / Specificity vs Threshold")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device)
            ys.append(batch["label"].cpu().numpy().ravel())
            ps.append(torch.sigmoid(model(x)).cpu().numpy().ravel())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    parser = argparse.ArgumentParser(description="Evaluate model performance on a representative subset.")
    parser.add_argument("--subset", required=True, help="Path to representative subset CSV.")
    parser.add_argument("--img_dir", required=True, help="Folder where subset images are stored.")
    parser.add_argument("--ckpt", required=True, help="Path to model checkpoint *_best.pt.")
    parser.add_argument("--backbone", required=True, help="Backbone short-name (same as training).")
    parser.add_argument("--clahe_mode", required=True,
                        choices=["none", "all", "gate"],
                        help="CLAHE mode: none=Model A, all=Model B, gate=deployed system.")
    parser.add_argument("--tag", required=True, help="Tag for output files.")
    parser.add_argument("--out", default=None, help="Output folder for metrics + plots.")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    subset_path = Path(args.subset)
    if not subset_path.exists():
        raise FileNotFoundError(f"Subset CSV not found: {subset_path}")

    if args.out is None:
        out_dir = subset_path.parent / "model"
    else:
        out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(subset_path)
    if "split" not in df.columns:
        df["split"] = "all"

    tmp_csv = out_dir / f"{args.tag}_subset.csv"
    df.to_csv(tmp_csv, index=False)

    csv_path = tmp_csv
    use_gate = args.clahe_mode == "gate"
    clahe_all = args.clahe_mode == "all"
    mean, std, img_size = get_normalization(args.backbone)

    dataset = ICHDataset(
        csv_path=str(csv_path), image_dir=args.img_dir,
        split="all", img_size=img_size, mean=mean, std=std,
        use_clahe_gate=use_gate, clahe_all=clahe_all, train=False,
    )

    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False,
                        num_workers=args.workers)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(args.backbone, num_classes=1, pretrained=False).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])

    y_true, y_prob = predict(model, loader, device)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")

    thresholds = np.linspace(0.05, 0.95, 19)
    f1_scores = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in thresholds]
    best_threshold = float(thresholds[int(np.argmax(f1_scores))])

    metrics_default = all_metrics(y_true, y_prob, threshold=0.5)
    metrics_best_f1 = all_metrics(y_true, y_prob, threshold=best_threshold)

    with open(out_dir / f"{args.tag}_metrics.json", "w") as f:
        json.dump({
            "tag": args.tag,
            "subset_csv": str(subset_path),
            "ckpt": str(args.ckpt),
            "backbone": args.backbone,
            "clahe_mode": args.clahe_mode,
            "n_samples": len(y_true),
            "n_positive": int((y_true == 1).sum()),
            "n_negative": int((y_true == 0).sum()),
            "auc": auc,
            "threshold_0.5": metrics_default,
            "threshold_best_f1": metrics_best_f1,
            "best_threshold": best_threshold,
        }, f, indent=2)

    plot_confusion(y_true, y_prob, 0.5, out_dir / f"{args.tag}_confusion_05.png")
    plot_confusion(y_true, y_prob, best_threshold, out_dir / f"{args.tag}_confusion_bestf1.png")
    plot_roc(y_true, y_prob, out_dir / f"{args.tag}_roc.png")
    plot_threshold_metrics(y_true, y_prob, out_dir / f"{args.tag}_thresholds.png")

    print(f"Saved metrics and plots to {out_dir}")
    print(f"AUC = {auc:.4f}")
    print(f"Threshold 0.5 F1 = {metrics_default['f1']:.4f}")
    print(f"Best-F1 threshold = {best_threshold:.2f} F1 = {metrics_best_f1['f1']:.4f}")


if __name__ == "__main__":
    main()
