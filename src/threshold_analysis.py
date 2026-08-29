"""
threshold_analysis.py - Fair comparison of two models at MATCHED sensitivity.

Why this exists
---------------
Comparing Model A and Model B at the same fixed threshold (0.5) is unfair when
CLAHE shifts the score distribution: Model B can look like it "loses sensitivity"
purely because 0.5 is no longer its right operating point. AUC (threshold-free)
already shows the two models are nearly equal. This script proves it directly by
asking: "At the SAME sensitivity, what specificity does each model give?"

It loads both checkpoints, runs inference on one test set, then reports:
  - AUC for each model (threshold-free, the fair headline metric)
  - For target sensitivities (e.g. 0.85 / 0.90 / 0.95): the threshold each model
    needs and the specificity it achieves there
  - Youden-J optimal operating point for each model
  - A ROC overlay plot (A vs B)

Example (RSNA test):
  py src/threshold_analysis.py ^
      --ckpt_a checkpoints/hybrid_large_384_reg/hybrid_large_384_reg_best.pt --mode_a none ^
      --ckpt_b checkpoints/hybrid_large_384_clahe/hybrid_large_384_clahe_best.pt --mode_b all ^
      --backbone mnv4_hybrid_large ^
      --csv data/processed_384/metadata.csv --img_dir data/processed_384/images ^
      --split test --tag rsna

Example (RS-local):
  py src/threshold_analysis.py ^
      --ckpt_a checkpoints/hybrid_large_384_reg/hybrid_large_384_reg_best.pt --mode_a none ^
      --ckpt_b checkpoints/hybrid_large_384_clahe/hybrid_large_384_clahe_best.pt --mode_b all ^
      --backbone mnv4_hybrid_large ^
      --csv "F:/CT SCAN ONLY/DATASET_RS/labels.csv" ^
      --img_dir "F:/CT SCAN ONLY/DATASET_RS/images" ^
      --split all --tag rs
"""

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ICHDataset
from model import build_model, get_normalization

CLAHE_MODES = {"none": (False, False), "all": (False, True), "gate": (True, False)}


def load_y_p(ckpt, backbone, csv, img_dir, split, clahe_mode, batch, workers, device):
    """Run a checkpoint on a test set under a CLAHE mode; return (y_true, y_prob)."""
    df = pd.read_csv(csv).copy()
    if split == "all":
        df["split"] = "all"
    elif "split" not in df.columns:
        raise ValueError(f"{csv} has no 'split' column. Use --split all.")
    tmp_csv = Path(tempfile.gettempdir()) / "synapse_thr_eval.csv"
    df.to_csv(tmp_csv, index=False)

    use_gate, clahe_all = CLAHE_MODES[clahe_mode]
    mean, std, img_size = get_normalization(backbone)
    ds = ICHDataset(str(tmp_csv), img_dir, split, img_size, mean, std,
                    use_clahe_gate=use_gate, clahe_all=clahe_all, train=False)
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)

    model = build_model(backbone, num_classes=1, pretrained=False).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    ys, ps = [], []
    with torch.no_grad():
        for b in tqdm(dl, desc=f"predict[{clahe_mode}]"):
            x = b["image"].to(device)
            ps.append(torch.sigmoid(model(x)).cpu().float().numpy().ravel())
            ys.append(b["label"].numpy().ravel())
    return np.concatenate(ys), np.concatenate(ps)


def op_at_sensitivity(y, p, target):
    """Operating point (threshold, sens, spec) that JUST reaches target sensitivity."""
    fpr, tpr, thr = roc_curve(y, p)
    mask = tpr >= target
    if not mask.any():
        return None
    idx = int(np.argmax(mask))
    return {"threshold": float(thr[idx]),
            "sensitivity": float(tpr[idx]),
            "specificity": float(1.0 - fpr[idx])}


def youden_point(y, p):
    """Youden-J optimal operating point."""
    fpr, tpr, thr = roc_curve(y, p)
    idx = int(np.argmax(tpr - fpr))
    return {"threshold": float(thr[idx]),
            "sensitivity": float(tpr[idx]),
            "specificity": float(1.0 - fpr[idx])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_a", required=True, help="Model A checkpoint (e.g. no-CLAHE).")
    ap.add_argument("--ckpt_b", required=True, help="Model B checkpoint (e.g. CLAHE).")
    ap.add_argument("--mode_a", default="none", choices=list(CLAHE_MODES))
    ap.add_argument("--mode_b", default="all", choices=list(CLAHE_MODES))
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--target_sens", type=float, nargs="+", default=[0.85, 0.90, 0.95],
                    help="Sensitivities to match across models.")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/ablation")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name_a", default="Model A (no CLAHE)")
    ap.add_argument("--name_b", default="Model B (CLAHE)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")

    y_a, p_a = load_y_p(args.ckpt_a, args.backbone, args.csv, args.img_dir,
                        args.split, args.mode_a, args.batch, args.workers, device)
    y_b, p_b = load_y_p(args.ckpt_b, args.backbone, args.csv, args.img_dir,
                        args.split, args.mode_b, args.batch, args.workers, device)

    auc_a = float(roc_auc_score(y_a, p_a))
    auc_b = float(roc_auc_score(y_b, p_b))

    # ---- ROC overlay plot ----
    fpr_a, tpr_a, _ = roc_curve(y_a, p_a)
    fpr_b, tpr_b, _ = roc_curve(y_b, p_b)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr_a, tpr_a, lw=2, label=f"{args.name_a}: AUC={auc_a:.4f}")
    ax.plot(fpr_b, tpr_b, lw=2, label=f"{args.name_b}: AUC={auc_b:.4f}")
    ax.plot([0, 1], [0, 1], ls="--", color="gray", alpha=0.6)
    for t in args.target_sens:
        ax.axhline(t, color="lightgray", lw=0.8, ls=":")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(f"ROC: {args.name_a} vs {args.name_b}  [{args.tag}]")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / f"roc_{args.tag}.png"
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    # ---- matched-sensitivity table ----
    rows = []
    for t in sorted(args.target_sens):
        oa = op_at_sensitivity(y_a, p_a, t)
        ob = op_at_sensitivity(y_b, p_b, t)
        rows.append({"target_sensitivity": t, "model_a": oa, "model_b": ob})

    ya_j = youden_point(y_a, p_a)
    yb_j = youden_point(y_b, p_b)

    result = {
        "tag": args.tag, "split": args.split,
        "name_a": args.name_a, "ckpt_a": args.ckpt_a, "mode_a": args.mode_a, "auc_a": auc_a,
        "name_b": args.name_b, "ckpt_b": args.ckpt_b, "mode_b": args.mode_b, "auc_b": auc_b,
        "n": int(len(y_a)), "n_pos": int((y_a == 1).sum()), "n_neg": int((y_a == 0).sum()),
        "matched_sensitivity": rows,
        "youden_a": ya_j, "youden_b": yb_j,
    }
    (out_dir / f"threshold_{args.tag}.json").write_text(json.dumps(result, indent=2))

    # ---- pretty print ----
    print("\n" + "=" * 68)
    print(f"  THRESHOLD ANALYSIS  [{args.tag}]   (N={len(y_a)}, "
          f"{int((y_a==1).sum())} ICH / {int((y_a==0).sum())} Normal)")
    print("=" * 68)
    print(f"  AUC (threshold-free, the FAIR metric):")
    print(f"     {args.name_a:24s}: {auc_a:.4f}")
    print(f"     {args.name_b:24s}: {auc_b:.4f}")
    print(f"     difference (B - A)     : {auc_b - auc_a:+.4f}")
    print("-" * 68)
    print("  Specificity at MATCHED sensitivity (apples-to-apples):")
    print(f"    {'target sens':>12} | {'A spec (thr)':>20} | {'B spec (thr)':>20}")
    for r in rows:
        t = r["target_sensitivity"]
        oa, ob = r["model_a"], r["model_b"]
        sa = f"{oa['specificity']:.3f} (@{oa['threshold']:.2f})" if oa else "n/a"
        sb = f"{ob['specificity']:.3f} (@{ob['threshold']:.2f})" if ob else "n/a"
        print(f"    {t:>12.2f} | {sa:>20} | {sb:>20}")
    print("-" * 68)
    print("  Youden-J optimal operating point (each model's own best threshold):")
    print(f"    {args.name_a}: sens={ya_j['sensitivity']:.3f} "
          f"spec={ya_j['specificity']:.3f} @thr={ya_j['threshold']:.2f}")
    print(f"    {args.name_b}: sens={yb_j['sensitivity']:.3f} "
          f"spec={yb_j['specificity']:.3f} @thr={yb_j['threshold']:.2f}")
    print("=" * 68)
    print(f"  ROC plot -> {plot_path}")
    print(f"  JSON     -> {out_dir / f'threshold_{args.tag}.json'}")
    print("=" * 68)
    print("  READING IT: if the two AUCs are ~equal and B's specificity at a")
    print("  MATCHED sensitivity is comparable to A's, then B's low sensitivity")
    print("  at threshold 0.5 was a CALIBRATION artifact, not a loss of skill.")
    print("=" * 68)


if __name__ == "__main__":
    main()