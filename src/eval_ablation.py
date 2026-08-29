"""
eval_ablation.py - Evaluate a trained checkpoint for the CLAHE ablation.

Reports (using the SAME preprocessing as training, via ICHDataset):
  - AUC (threshold-independent: the FAIR headline metric for A vs B)
  - Metrics at threshold 0.5
  - Metrics at the Youden-optimal threshold (max sensitivity+specificity-1)
  - Specificity at the operating point with sensitivity >= 90% (clinical)
Also saves the raw probabilities (.npz) so any threshold analysis can be
redone later WITHOUT re-running inference.

CLAHE modes:
  none  -> no CLAHE          (use for Model A)
  all   -> CLAHE every image (use for Model B)
  gate  -> conditional CLAHE (the deployed two-stage system)

Handles CSVs WITHOUT a 'split' column (e.g. RS-local labels.csv):
just pass --split all and every row is used.

NOTE on thresholds: Youden / sens>=90% here are picked ON THE SAME SET, so
they are slightly optimistic ("oracle"). For final paper numbers, pick the
threshold on the VALIDATION set and apply it to test. For a FAIR A-vs-B
comparison, AUC needs no threshold and is the cleanest number to report.

Examples (PowerShell uses ^ for line continuation):

  # Model A on RSNA test, no CLAHE
  py src/eval_ablation.py --ckpt checkpoints/hybrid_large_384_reg/hybrid_large_384_reg_best.pt ^
      --backbone mnv4_hybrid_large ^
      --csv data/processed_384/metadata.csv --img_dir data/processed_384/images ^
      --split test --clahe_mode none --tag A_rsna

  # Model B on RS-local, CLAHE-all
  py src/eval_ablation.py --ckpt checkpoints/hybrid_large_384_clahe/hybrid_large_384_clahe_best.pt ^
      --backbone mnv4_hybrid_large ^
      --csv "F:/CT SCAN ONLY/DATASET_RS/labels.csv" ^
      --img_dir "F:/CT SCAN ONLY/DATASET_RS/images" ^
      --split all --clahe_mode all --tag B_rs
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ICHDataset
from model import build_model, get_normalization

# mode -> (use_clahe_gate, clahe_all)
CLAHE_MODES = {
    "none": (False, False),
    "all":  (False, True),
    "gate": (True,  False),
}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for batch in tqdm(loader, desc="Predicting"):
        x = batch["image"].to(device)
        ps.append(torch.sigmoid(model(x)).cpu().float().numpy().ravel())
        ys.append(batch["label"].numpy().ravel())
    return np.concatenate(ys), np.concatenate(ps)


def metrics_at(y, p, thr):
    """Sensitivity, specificity, balanced accuracy at a given threshold."""
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn + 1e-9)
    spec = tn / (tn + fp + 1e-9)
    bal = (sens + spec) / 2.0
    return dict(thr=float(thr), sens=float(sens), spec=float(spec),
                bal_acc=float(bal), tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to a *_best.pt checkpoint.")
    ap.add_argument("--backbone", required=True,
                    help="Use the SAME backbone short-name you used for Model A.")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--split", default="test",
                    help="'test'/'val'/'train' for RSNA, or 'all' for CSVs "
                         "without a split column (e.g. RS-local).")
    ap.add_argument("--clahe_mode", required=True, choices=list(CLAHE_MODES),
                    help="none = Model A; all = Model B; gate = deployed system.")
    ap.add_argument("--tag", required=True, help="Label for this run in the output JSON.")
    ap.add_argument("--out", default="results/ablation")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--target_sens", type=float, default=0.90,
                    help="Clinical operating point: report specificity at this sensitivity.")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # --- Handle CSVs with or without a 'split' column ---
    df = pd.read_csv(args.csv).copy()
    if args.split == "all":
        df["split"] = "all"            # inject so every row is selected
    elif "split" not in df.columns:
        raise ValueError(
            f"{args.csv} has no 'split' column. Use --split all to evaluate every row."
        )
    tmp_csv = Path(tempfile.gettempdir()) / "synapse_ablation_eval.csv"
    df.to_csv(tmp_csv, index=False)

    use_gate, clahe_all = CLAHE_MODES[args.clahe_mode]
    mean, std, img_size = get_normalization(args.backbone)
    print(f"Backbone: {args.backbone}  input: {img_size}x{img_size}  "
          f"CLAHE mode: {args.clahe_mode}")

    ds = ICHDataset(
        csv_path=str(tmp_csv), image_dir=args.img_dir, split=args.split,
        img_size=img_size, mean=mean, std=std,
        use_clahe_gate=use_gate, clahe_all=clahe_all, train=False,
    )
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    model = build_model(args.backbone, num_classes=1, pretrained=False).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])

    y, p = predict(model, dl, device)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())

    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")

    # threshold sweep via ROC
    fpr, tpr, thr_arr = roc_curve(y, p)

    # Youden-optimal threshold
    youden = tpr - fpr
    j = int(np.argmax(youden))
    thr_opt = float(thr_arr[j])
    m_opt = metrics_at(y, p, thr_opt)

    # specificity at sensitivity >= target (highest spec among those points)
    ok = tpr >= args.target_sens
    if ok.any():
        idxs = np.where(ok)[0]
        best = idxs[np.argmin(fpr[idxs])]   # min FPR = max specificity
        thr_t = float(thr_arr[best])
        m_t = metrics_at(y, p, thr_t)
    else:
        m_t = dict(thr=float("nan"), sens=float("nan"), spec=float("nan"),
                   bal_acc=float("nan"), tp=0, tn=0, fp=0, fn=0)

    m_05 = metrics_at(y, p, 0.5)

    bigger = max(n_pos, n_neg)
    imbalanced = (min(n_pos, n_neg) / bigger) < 0.8 if bigger else False

    result = {
        "tag": args.tag, "checkpoint": args.ckpt, "csv": args.csv,
        "split": args.split, "clahe_mode": args.clahe_mode,
        "n_samples": int(len(y)), "n_positive": n_pos, "n_negative": n_neg,
        "auc": auc,
        "at_0.5": m_05,
        "at_youden": m_opt,
        f"at_sens>={args.target_sens}": m_t,
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}.json").write_text(json.dumps(result, indent=2))
    np.savez(out_dir / f"{args.tag}_probs.npz", y=y, p=p)

    print(f"\n{'='*66}")
    print(f"  {args.tag}   (CLAHE={args.clahe_mode}, split={args.split})")
    print(f"  N = {len(y)}   ({n_pos} ICH / {n_neg} Normal)"
          + ("   [IMBALANCED]" if imbalanced else ""))
    print(f"  {'-'*62}")
    print(f"  AUC (fair, threshold-free) ......... {auc:.4f}")
    print(f"  {'-'*62}")
    print(f"  {'operating point':<26}{'thr':>6} {'Sens':>8} {'Spec':>8} {'BalAcc':>8}")
    print(f"  {'@ 0.5 (arbitrary)':<26}{m_05['thr']:>6.2f} "
          f"{m_05['sens']:>8.3f} {m_05['spec']:>8.3f} {m_05['bal_acc']:>8.3f}")
    print(f"  {'@ Youden-optimal':<26}{m_opt['thr']:>6.2f} "
          f"{m_opt['sens']:>8.3f} {m_opt['spec']:>8.3f} {m_opt['bal_acc']:>8.3f}")
    print(f"  {('@ sens>=' + str(args.target_sens)):<26}{m_t['thr']:>6.2f} "
          f"{m_t['sens']:>8.3f} {m_t['spec']:>8.3f} {m_t['bal_acc']:>8.3f}")
    print(f"  {'-'*62}")
    print(f"  Saved -> {out_dir / f'{args.tag}.json'}  (+ _probs.npz)")
    print(f"{'='*66}")


if __name__ == "__main__":
    main()