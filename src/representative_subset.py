"""
representative_subset.py - Create a 30-50 image representative test set for paper reporting.

This script selects a small, reproducible subset from an existing labeled dataset.
It can optionally copy the selected images into an output folder for manual review.

Example:
    py src/representative_subset.py \
        --csv data/external_rsna/labels.csv \
        --img_dir data/external_rsna/images \
        --split all \
        --n_samples 40 \
        --balanced \
        --out results/representative/rsna_40

    py src/representative_subset.py \
        --csv "F:/CT SCAN ONLY/DATASET_RS/labels.csv" \
        --img_dir "F:/CT SCAN ONLY/DATASET_RS/images" \
        --split all \
        --n_samples 40 \
        --balanced \
        --out results/representative/rs_local_40
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def load_csv(csv_path, split):
    df = pd.read_csv(csv_path)
    if split == "all":
        if "split" not in df.columns:
            df["split"] = "all"
    else:
        if "split" not in df.columns:
            raise ValueError(
                f"CSV {csv_path} has no 'split' column. Use --split all or provide a CSV with split information."
            )
        df = df[df["split"] == split].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"No samples found for split={split} in {csv_path}")
    return df


def stratified_sample(df, n, balanced, seed):
    if n <= 0:
        raise ValueError("--n_samples must be > 0")
    if n > len(df):
        raise ValueError(f"Requested {n} samples, but only {len(df)} rows are available.")

    labels = sorted(df["label"].unique())
    if balanced and len(labels) == 2:
        n_per_label = n // 2
        counts = {label: n_per_label for label in labels}
        if n % 2 != 0:
            counts[labels[0]] += 1
    else:
        dist = df["label"].value_counts(normalize=True).sort_index()
        counts = {
            int(label): int(round(frac * n))
            for label, frac in dist.items()
        }
        diff = n - sum(counts.values())
        if diff != 0:
            remainders = {
                int(label): frac * n - counts[int(label)]
                for label, frac in dist.items()
            }
            order = sorted(remainders, key=remainders.get, reverse=(diff > 0))
            for label in order[:abs(diff)]:
                counts[label] += 1 if diff > 0 else -1

    sample_frames = []
    rng = np.random.default_rng(seed)
    for label, count in counts.items():
        available = df[df["label"] == label]
        if count <= 0:
            continue
        if count > len(available):
            raise ValueError(
                f"Not enough examples for label={label}: requested {count}, available {len(available)}"
            )
        sample_frames.append(
            available.sample(n=count, random_state=int(rng.integers(2 ** 31))).reset_index(drop=True)
        )

    subset = pd.concat(sample_frames).sample(frac=1, random_state=seed).reset_index(drop=True)
    return subset


def summarize(df):
    counts = df["label"].value_counts().sort_index()
    summary = {
        "n_samples": len(df),
        "labels": {int(label): int(count) for label, count in counts.items()},
    }
    if "source" in df.columns:
        summary["sources"] = df["source"].value_counts().to_dict()
    return summary


def copy_images(df, img_dir, out_dir):
    out_images = out_dir / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    copied = 0
    for fname in df["filename"]:
        src = Path(img_dir) / fname
        if not src.exists():
            raise FileNotFoundError(f"Image not found: {src}")
        dst = out_images / fname
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
    return copied


def main():
    parser = argparse.ArgumentParser(description="Select a small representative subset for paper reporting.")
    parser.add_argument("--csv", required=True, help="Path to labels CSV.")
    parser.add_argument("--img_dir", required=True, help="Root folder for image filenames.")
    parser.add_argument("--split", default="all",
                        help="CSV split to use (test/val/train/all). If the CSV has no split column, use all.")
    parser.add_argument("--n_samples", type=int, default=40,
                        help="Total size of the representative subset (30-50 recommended).")
    parser.add_argument("--balanced", action="store_true",
                        help="If enabled and there are exactly 2 labels, sample equal counts per class.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", required=True, help="Tag used for output filenames.")
    parser.add_argument("--out", default="results/representative",
                        help="Output folder for subset CSV + metadata.")
    parser.add_argument("--copy_images", action="store_true",
                        help="Copy the selected images into the output folder for manual inspection.")
    args = parser.parse_args()

    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_csv(args.csv, args.split)
    subset = stratified_sample(df, args.n_samples, args.balanced, args.seed)

    subset_csv = out_dir / f"{args.tag}_subset.csv"
    subset.to_csv(subset_csv, index=False)

    summary = summarize(subset)
    summary_path = out_dir / f"{args.tag}_summary.json"
    summary.update({
        "source_csv": str(args.csv),
        "img_dir": str(args.img_dir),
        "split": args.split,
        "tag": args.tag,
        "seed": args.seed,
    })
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"Representative subset saved to: {subset_csv}")
    print(json.dumps(summary, indent=2))

    if args.copy_images:
        copied = copy_images(subset, args.img_dir, out_dir)
        print(f"Copied {copied} images to {out_dir / 'images'}")


if __name__ == "__main__":
    main()
