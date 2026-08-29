"""
rep_eval_clahe.py - Run CLAHE quality metrics on the representative subset.

This reuses the same SSIM/PSNR/MSE definitions from src/clahe_quality_eval.py.
It evaluates one CLAHE combo (default clip=2.0, tile=8) or multiple combos
on the selected subset and saves a small report.

Example:
    py src/rep_eval_clahe.py \
        --subset results/representative/rsna_40/rsna_40_subset.csv \
        --img_dir data/external_rsna/images \
        --out results/representative/rsna_40/clahe
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import mean_squared_error as sk_mse
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim


def shannon_entropy(img_u8):
    hist = np.bincount(img_u8.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def apply_clahe(img_u8, clip, tile):
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile)))
    return clahe.apply(img_u8)


def main():
    parser = argparse.ArgumentParser(description="Evaluate CLAHE image-quality metrics on a small representative subset.")
    parser.add_argument("--subset", required=True, help="Path to representative subset CSV.")
    parser.add_argument("--img_dir", required=True, help="Root folder where subset filenames are stored.")
    parser.add_argument("--out", default=None, help="Output folder for the report. Defaults to subset folder.")
    parser.add_argument("--clips", type=float, nargs="+", default=[2.0],
                        help="CLAHE clip limits to evaluate.")
    parser.add_argument("--tiles", type=int, nargs="+", default=[8],
                        help="CLAHE tile sizes to evaluate.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    subset_path = Path(args.subset)
    if not subset_path.exists():
        raise FileNotFoundError(f"Subset CSV not found: {subset_path}")
    if args.out is None:
        out_dir = subset_path.parent / "clahe"
    else:
        out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(subset_path)
    img_dir = Path(args.img_dir)
    paths = [img_dir / fn for fn in df["filename"]]
    images = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found: {p}")
        images.append(img)

    base_contrast = float(np.mean([im.std() for im in images]))
    base_entropy = float(np.mean([shannon_entropy(im) for im in images]))

    report = {
        "tag": subset_path.stem,
        "n_images": len(images),
        "baseline": {
            "contrast": base_contrast,
            "entropy": base_entropy,
        },
        "results": [],
    }

    for clip in args.clips:
        for tile in args.tiles:
            c_after, e_after, ssims, psnrs, mses = [], [], [], [], []
            for im in images:
                ce = apply_clahe(im, clip, tile)
                c_after.append(float(ce.std()))
                e_after.append(shannon_entropy(ce))
                ssims.append(float(sk_ssim(im, ce, data_range=255)))
                psnrs.append(float(sk_psnr(im, ce, data_range=255)))
                mses.append(float(sk_mse(im, ce)))

            row = {
                "clip": float(clip),
                "tile": int(tile),
                "contrast_after": float(np.mean(c_after)),
                "contrast_gain": float(np.mean(c_after) - base_contrast),
                "entropy_after": float(np.mean(e_after)),
                "entropy_gain": float(np.mean(e_after) - base_entropy),
                "ssim": float(np.mean(ssims)),
                "psnr": float(np.mean(psnrs)),
                "mse": float(np.mean(mses)),
            }
            report["results"].append(row)
            print(f"clip={clip} tile={tile} | contrast {row['contrast_after']:.2f} (+{row['contrast_gain']:.2f}) | entropy {row['entropy_after']:.3f} (+{row['entropy_gain']:.3f}) | SSIM {row['ssim']:.3f} | PSNR {row['psnr']:.2f} | MSE {row['mse']:.1f}")

    report_path = out_dir / f"{subset_path.stem}_clahe_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Saved CLAHE report to {report_path}")


if __name__ == "__main__":
    main()
