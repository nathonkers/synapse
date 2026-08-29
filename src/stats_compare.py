"""
stats_compare.py - Statistical comparison of Model A vs Model B (AUC + operating point).

Adds confidence intervals and a significance test to the A-vs-B comparison, so
claims like "CLAHE improves AUC by 0.011 on RS-local" are reported honestly
(with uncertainty), not as bare point estimates.

Method: STRATIFIED PAIRED BOOTSTRAP (resample positives and negatives with
replacement, preserving prevalence; both models scored on the SAME resampled
patients each round). Reports:
  - AUC of each model with 95% CI
  - AUC difference (B - A) with 95% CI and a two-sided bootstrap p-value
  - Specificity gain at a matched sensitivity, with 95% CI

Why bootstrap (not DeLong): for small positive counts (e.g. n=91), the
bootstrap makes no asymptotic-normality assumption and is more trustworthy.
It agrees with DeLong as n grows.

NOTE: p-values and CIs quantify sampling uncertainty on THIS dataset. They do
NOT fix single-center bias - that remains a stated limitation.

Example (RS-local):
  py src/stats_compare.py ^
      --ckpt_a checkpoints/hybrid_large_384_reg/hybrid_large_384_reg_best.pt --mode_a none ^
      --ckpt_b checkpoints/hybrid_large_384_clahe/hybrid_large_384_clahe_best.pt --mode_b all ^
      --backbone mnv4_hybrid_large ^
      --csv "F:/CT SCAN ONLY/DATASET_RS/labels.csv" ^
      --img_dir "F:/CT SCAN ONLY/DATASET_RS/images" --split all --tag rs

Example (RSNA):
  py src/stats_compare.py ^
      --ckpt_a checkpoints/hybrid_large_384_reg/hybrid_large_384_reg_best.pt --mode_a none ^
      --ckpt_b checkpoints/hybrid_large_384_clahe/hybrid_large_384_clahe_best.pt --mode_b all ^
      --backbone mnv4_hybrid_large ^
      --csv data/processed_384/metadata.csv --img_dir data/processed_384/images ^
      --split test --tag rsna
"""

import argparse
import json
import tempfile
from pathlib import Path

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
    df = pd.read_csv(csv).copy()
    if split == "all":
        df["split"] = "all"
    elif "split" not in df.columns:
        raise ValueError(f"{csv} has no 'split' column. Use --split all.")
    tmp_csv = Path(tempfile.gettempdir()) / "synapse_stats_eval.csv"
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


def spec_at_sens(y, p, target):
    fpr, tpr, _ = roc_curve(y, p)
    mask = tpr >= target
    if not mask.any():
        return np.nan
    return float(1.0 - fpr[int(np.argmax(mask))])


def ci(arr, lo=2.5, hi=97.5):
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    return float(np.percentile(arr, lo)), float(np.percentile(arr, hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_a", required=True)
    ap.add_argument("--ckpt_b", required=True)
    ap.add_argument("--mode_a", default="none", choices=list(CLAHE_MODES))
    ap.add_argument("--mode_b", default="all", choices=list(CLAHE_MODES))
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--target_sens", type=float, default=0.90)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/ablation")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name_a", default="Model A (no CLAHE)")
    ap.add_argument("--name_b", default="Model B (CLAHE)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")

    y, p_a = load_y_p(args.ckpt_a, args.backbone, args.csv, args.img_dir,
                      args.split, args.mode_a, args.batch, args.workers, device)
    y2, p_b = load_y_p(args.ckpt_b, args.backbone, args.csv, args.img_dir,
                       args.split, args.mode_b, args.batch, args.workers, device)
    assert np.array_equal(y, y2), "Label order mismatch between the two runs!"

    # ---- point estimates on the full sample ----
    auc_a = float(roc_auc_score(y, p_a))
    auc_b = float(roc_auc_score(y, p_b))
    diff_auc = auc_b - auc_a
    spec_a = spec_at_sens(y, p_a, args.target_sens)
    spec_b = spec_at_sens(y, p_b, args.target_sens)
    diff_spec = spec_b - spec_a

    # ---- stratified paired bootstrap ----
    rng = np.random.default_rng(args.seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    b_auc_a, b_auc_b, b_diff_auc, b_diff_spec = [], [], [], []
    for _ in range(args.n_boot):
        ip = rng.choice(pos, size=len(pos), replace=True)
        ineg = rng.choice(neg, size=len(neg), replace=True)
        idx = np.concatenate([ip, ineg])
        yb = y[idx]
        aa = roc_auc_score(yb, p_a[idx])
        ab = roc_auc_score(yb, p_b[idx])
        b_auc_a.append(aa)
        b_auc_b.append(ab)
        b_diff_auc.append(ab - aa)
        sa = spec_at_sens(yb, p_a[idx], args.target_sens)
        sb = spec_at_sens(yb, p_b[idx], args.target_sens)
        b_diff_spec.append(sb - sa)

    d = np.asarray(b_diff_auc)
    p_two = 2.0 * min(np.mean(d <= 0), np.mean(d >= 0))
    p_two = float(min(p_two, 1.0))

    auc_a_ci = ci(b_auc_a)
    auc_b_ci = ci(b_auc_b)
    diff_auc_ci = ci(b_diff_auc)
    diff_spec_ci = ci(b_diff_spec)

    result = {
        "tag": args.tag, "split": args.split, "n": int(len(y)),
        "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
        "n_boot": args.n_boot, "target_sensitivity": args.target_sens,
        "auc_a": auc_a, "auc_a_ci95": auc_a_ci,
        "auc_b": auc_b, "auc_b_ci95": auc_b_ci,
        "diff_auc_b_minus_a": diff_auc, "diff_auc_ci95": diff_auc_ci,
        "bootstrap_p_two_sided": p_two,
        "spec_a_at_sens": spec_a, "spec_b_at_sens": spec_b,
        "diff_spec_b_minus_a": diff_spec, "diff_spec_ci95": diff_spec_ci,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"stats_{args.tag}.json").write_text(json.dumps(result, indent=2))

    sig = "SIGNIFICANT (CI excludes 0)" if (diff_auc_ci[0] > 0 or diff_auc_ci[1] < 0) \
        else "NOT significant (CI includes 0)"

    print("\n" + "=" * 70)
    print(f"  STATISTICAL COMPARISON  [{args.tag}]   "
          f"(N={len(y)}, {int((y==1).sum())} ICH / {int((y==0).sum())} Normal)")
    print(f"  {args.n_boot} stratified paired bootstrap resamples")
    print("=" * 70)
    print(f"  AUC {args.name_a:22s}: {auc_a:.4f}  95% CI [{auc_a_ci[0]:.4f}, {auc_a_ci[1]:.4f}]")
    print(f"  AUC {args.name_b:22s}: {auc_b:.4f}  95% CI [{auc_b_ci[0]:.4f}, {auc_b_ci[1]:.4f}]")
    print("-" * 70)
    print(f"  AUC difference (B - A): {diff_auc:+.4f}  "
          f"95% CI [{diff_auc_ci[0]:+.4f}, {diff_auc_ci[1]:+.4f}]")
    print(f"  Two-sided bootstrap p-value: {p_two:.3f}   -> {sig}")
    print("-" * 70)
    print(f"  Specificity at sensitivity={args.target_sens:.2f}:")
    print(f"     {args.name_a}: {spec_a:.3f}    {args.name_b}: {spec_b:.3f}")
    print(f"     gain (B - A): {diff_spec:+.3f}  "
          f"95% CI [{diff_spec_ci[0]:+.3f}, {diff_spec_ci[1]:+.3f}]")
    print("=" * 70)
    print("  HONEST READING:")
    if diff_auc_ci[0] > 0:
        print("   - B's AUC advantage is statistically supported on this dataset.")
    elif diff_auc_ci[1] < 0:
        print("   - A's AUC advantage is statistically supported on this dataset.")
    else:
        print("   - The AUC difference is small relative to noise: report it as a")
        print("     TREND, not a proven effect. (Expected with few positives.)")
    print("   - CIs/p-values reflect sampling noise only; single-center bias")
    print("     remains a separate, stated limitation.")
    print("=" * 70)
    print(f"  JSON -> {out_dir / f'stats_{args.tag}.json'}")
    print("=" * 70)


if __name__ == "__main__":
    main()