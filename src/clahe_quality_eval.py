"""
clahe_quality_eval.py - Image-quality evaluation of CLAHE parameter combos.

Where this fits in the pipeline:
    CT data -> [THIS SCRIPT: try CLAHE combos, measure quality] -> pick params
            -> train MobileNetV4 -> detection metrics (AUC etc.)

This is the IMAGE-QUALITY side (measures CLAHE, NOT the model). For each
(clip_limit, tile_grid) combo it computes, per image, then averages:

  SELECTION metrics (use THESE to choose params):
    - contrast (std of intensities)  : higher after CLAHE = more contrast
    - entropy (Shannon)              : higher after CLAHE = more visible detail
    - SSIM(original, CLAHE)          : structure-preservation CHECK
                                       (keep reasonably high; do NOT maximize)

  REPORTED-FOR-TRANSPARENCY metrics (do NOT pick params by these):
    - PSNR(original, CLAHE)          : lower just means MORE enhancement
    - MSE(original, CLAHE)           : higher just means MORE enhancement

IMPORTANT (honest methodology):
PSNR/MSE measure how SIMILAR the output is to the ORIGINAL. CLAHE's job is to
CHANGE the image, so a combo that barely enhances scores "best" on PSNR/MSE -
which is backwards. Choose params by contrast/entropy GAIN while keeping SSIM
high (anatomy preserved). PSNR/MSE are reported only because reviewers expect
the standard metrics.

Requires scikit-image:
    pip install scikit-image --break-system-packages

Example (RS-local, real clinical images):
    py src/clahe_quality_eval.py ^
        --csv "F:/CT SCAN ONLY/DATASET_RS/labels.csv" ^
        --img_dir "F:/CT SCAN ONLY/DATASET_RS/images" ^
        --split all --sample 400 --tag rs_local

Example (RSNA, the training data):
    py src/clahe_quality_eval.py ^
        --csv data/processed_384/metadata.csv ^
        --img_dir data/processed_384/images ^
        --split test --sample 400 --tag rsna
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.metrics import mean_squared_error as sk_mse
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim


def shannon_entropy(img_u8):
    """Shannon entropy (bits) of an 8-bit grayscale image."""
    hist = np.bincount(img_u8.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def apply_clahe(img_u8, clip, tile):
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile)))
    return clahe.apply(img_u8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--split", default="all")
    ap.add_argument("--sample", type=int, default=400,
                    help="Number of images to sample (0 = use all).")
    ap.add_argument("--clips", type=float, nargs="+", default=[1.0, 2.0, 3.0, 4.0])
    ap.add_argument("--tiles", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/clahe_quality")
    args = ap.parse_args()

    # ---- load & sample image list ----
    df = pd.read_csv(args.csv).copy()
    if args.split == "all":
        df["split"] = "all"
    elif "split" in df.columns:
        df = df[df["split"] == args.split].reset_index(drop=True)
    else:
        raise ValueError(f"{args.csv} has no 'split' column. Use --split all.")
    df = df[df["split"] == args.split].reset_index(drop=True)

    if args.sample and args.sample < len(df):
        df = df.sample(n=args.sample, random_state=args.seed).reset_index(drop=True)

    img_dir = Path(args.img_dir)
    paths = [img_dir / fn for fn in df["filename"]]
    print(f"Evaluating CLAHE quality on {len(paths)} images "
          f"({len(args.clips)} clips x {len(args.tiles)} tiles "
          f"= {len(args.clips) * len(args.tiles)} combos)...")

    # ---- load images once; record baseline (original) contrast/entropy ----
    imgs = []
    base_contrast, base_entropy = [], []
    for p in paths:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        imgs.append(im)
        base_contrast.append(float(im.std()))
        base_entropy.append(shannon_entropy(im))
    base_contrast = float(np.mean(base_contrast))
    base_entropy = float(np.mean(base_entropy))
    print(f"  Baseline (original): contrast(std)={base_contrast:.2f}  "
          f"entropy={base_entropy:.3f}  (n={len(imgs)})")

    # ---- sweep combos ----
    results = []
    for clip in args.clips:
        for tile in args.tiles:
            c_after, e_after, ssims, psnrs, mses = [], [], [], [], []
            for im in imgs:
                ce = apply_clahe(im, clip, tile)
                c_after.append(float(ce.std()))
                e_after.append(shannon_entropy(ce))
                ssims.append(float(sk_ssim(im, ce, data_range=255)))
                psnrs.append(float(sk_psnr(im, ce, data_range=255)))
                mses.append(float(sk_mse(im, ce)))
            row = {
                "clip": clip, "tile": f"{tile}x{tile}",
                "contrast_after": float(np.mean(c_after)),
                "contrast_gain": float(np.mean(c_after) - base_contrast),
                "entropy_after": float(np.mean(e_after)),
                "entropy_gain": float(np.mean(e_after) - base_entropy),
                "ssim": float(np.mean(ssims)),
                "psnr": float(np.mean(psnrs)),
                "mse": float(np.mean(mses)),
            }
            results.append(row)
            print(f"  clip={clip:<4} tile={tile}x{tile:<3} | "
                  f"contrast {row['contrast_after']:6.2f} (+{row['contrast_gain']:5.2f}) | "
                  f"entropy {row['entropy_after']:.3f} (+{row['entropy_gain']:.3f}) | "
                  f"SSIM {row['ssim']:.3f} | PSNR {row['psnr']:5.2f} | MSE {row['mse']:7.1f}")

    res_df = pd.DataFrame(results)

    # ---- save table ----
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.tag}.csv"
    res_df.to_csv(csv_path, index=False)
    (out_dir / f"{args.tag}.json").write_text(json.dumps(
        {"baseline_contrast": base_contrast, "baseline_entropy": base_entropy,
         "n_images": len(imgs), "combos": results}, indent=2))

    # ---- figure: the SELECTION metrics (contrast & entropy gain) + SSIM ----
    labels = [f"c{r['clip']}\n{r['tile']}" for r in results]
    x = np.arange(len(results))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].bar(x, [r["contrast_after"] for r in results], color="#2a9d8f")
    axes[0].axhline(base_contrast, color="gray", ls="--", label="original")
    axes[0].set_title("Contrast (std) - higher = more contrast")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8); axes[0].legend()
    axes[1].bar(x, [r["entropy_after"] for r in results], color="#e9c46a")
    axes[1].axhline(base_entropy, color="gray", ls="--", label="original")
    axes[1].set_title("Entropy - higher = more detail")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8); axes[1].legend()
    axes[2].bar(x, [r["ssim"] for r in results], color="#264653")
    axes[2].set_title("SSIM vs original - structure check (not maximize)")
    axes[2].set_ylim(0, 1)
    axes[2].set_xticks(x); axes[2].set_xticklabels(labels, fontsize=8)
    fig.suptitle(f"CLAHE quality sweep [{args.tag}]  (x-axis: clip / tile)")
    fig.tight_layout()
    fig_path = out_dir / f"{args.tag}_quality.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    # ---- honest interpretation ----
    # NOTE: image-quality metrics trade off MONOTONICALLY (contrast/entropy rise
    # with aggressiveness; SSIM/PSNR fall). So there is no single "best" combo by
    # quality alone. We therefore (a) flag the most aggressive combo that still
    # keeps structure (SSIM>=0.5), and (b) print the literature-standard combo
    # (clip=2, tile=8x8) for direct comparison.
    safe = res_df[res_df["ssim"] >= 0.5].copy()
    pool = safe if len(safe) else res_df.copy()
    most_aggr = pool.sort_values(["contrast_gain", "entropy_gain"],
                                 ascending=False).iloc[0]
    std_row = res_df[(res_df["clip"] == 2.0) & (res_df["tile"] == "8x8")]

    print("\n" + "=" * 72)
    print(f"  CLAHE QUALITY SWEEP  [{args.tag}]   (n={len(imgs)} images)")
    print("=" * 72)
    print(f"  Baseline original: contrast={base_contrast:.2f}  entropy={base_entropy:.3f}")
    print("-" * 72)
    print("  IMPORTANT - image-quality metrics CANNOT pick params on their own:")
    print("    * contrast & entropy keep RISING as CLAHE gets more aggressive")
    print("    * SSIM, PSNR keep FALLING as CLAHE gets more aggressive")
    print("    -> they DESCRIBE the enhancement; they do not have an interior optimum.")
    print("    -> the true optimum is the DETECTION task (AUC), or literature standard.")
    print("-" * 72)
    if len(std_row):
        s = std_row.iloc[0]
        print("  Literature-standard combo (what you trained with): clip=2.0, tile=8x8")
        print(f"     contrast {s['contrast_after']:.2f} (+{s['contrast_gain']:.2f}), "
              f"entropy {s['entropy_after']:.3f} (+{s['entropy_gain']:.3f}), "
              f"SSIM {s['ssim']:.3f}, PSNR {s['psnr']:.2f}")
        print("     -> If this shows clear contrast+entropy gain with SSIM still high,")
        print("        your trained model's CLAHE setting is well-justified. Good.")
    print("-" * 72)
    print(f"  Most aggressive within SSIM>=0.5 guard: clip={most_aggr['clip']}, "
          f"tile={most_aggr['tile']} (contrast +{most_aggr['contrast_gain']:.2f}).")
    print("     CAUTION: maximal contrast also amplifies NOISE - do NOT pick this")
    print("     just because the bars are tallest. Aggressive != better for the model.")
    print("-" * 72)
    print("  PSNR/MSE: reported for completeness ONLY. Lower PSNR / higher MSE simply")
    print("  means stronger enhancement (CLAHE departs from the original on purpose).")
    print("  They are NOT a selection criterion for contrast enhancement.")
    print("=" * 72)
    print(f"  Table -> {csv_path}")
    print(f"  Plot  -> {fig_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()