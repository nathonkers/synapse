"""
Build a balanced 40,000-slice subset of the RSNA dataset.

What this script does:
  1. Reads stage_2_train.csv (labels for all 752,803 slices)
  2. Filters to only the 'any' rows (binary: hemorrhage yes/no)
  3. Randomly picks 20,000 positive + 20,000 negative slices
  4. Converts each DICOM file to a 224x224 PNG using brain windowing
  5. Splits into train/val/test (70/15/15) and writes metadata.csv

Run this AFTER you have:
  - Downloaded the dataset zip
  - Extracted it (we'll do that step before running this)
  - Confirmed E:\\rsna_data\\stage_2_train\\ contains ~752k .dcm files
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Brain window: WL=40 HU, WW=80 HU
# This is what radiologists use to evaluate brain tissue and most ICH types.
BRAIN_WINDOW_LEVEL = 40
BRAIN_WINDOW_WIDTH = 80

TARGET_SIZE = 224  # MobileNetV4 input size
RANDOM_SEED = 42   # for reproducibility


def dicom_to_uint8(dcm_path):
    """Read a DICOM file, apply HU rescale + brain window, return 224x224 uint8."""
    dcm = pydicom.dcmread(str(dcm_path))
    img = dcm.pixel_array.astype(np.float32)

    # 1) Convert raw pixel values to Hounsfield Units
    slope = float(getattr(dcm, "RescaleSlope", 1))
    intercept = float(getattr(dcm, "RescaleIntercept", 0))
    img = img * slope + intercept

    # 2) Some RSNA scans have a 12-bit storage bug (negative HU off by 4096)
    bits_stored = getattr(dcm, "BitsStored", 16)
    pixel_repr = getattr(dcm, "PixelRepresentation", 0)
    if bits_stored == 12 and pixel_repr == 0 and intercept > -100:
        img[img >= 4096] -= 4096

    # 3) Apply brain window: keep only HU values in [0, 80], clip the rest
    lo = BRAIN_WINDOW_LEVEL - BRAIN_WINDOW_WIDTH / 2
    hi = BRAIN_WINDOW_LEVEL + BRAIN_WINDOW_WIDTH / 2
    img = np.clip(img, lo, hi)
    img = (img - lo) / (hi - lo)  # normalize to [0, 1]
    img = (img * 255).astype(np.uint8)

    # 4) Resize to model input size
    img = cv2.resize(img, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=r"E:\rsna_data\rsna-intracranial-hemorrhage-detection\stage_2_train.csv",
                        help="Path to the RSNA training CSV.")
    parser.add_argument("--dicom_dir", default=r"E:\rsna_data\rsna-intracranial-hemorrhage-detection\stage_2_train",
                        help="Folder containing all .dcm files.")
    parser.add_argument("--out", default=r"data\processed",
                        help="Where to save PNGs and metadata.csv (laptop SSD).")
    parser.add_argument("--n_pos", type=int, default=20000,
                        help="Number of positive (hemorrhage) slices.")
    parser.add_argument("--n_neg", type=int, default=20000,
                        help="Number of negative (no hemorrhage) slices.")
    args = parser.parse_args()

    # Validate input paths
    if not Path(args.csv).exists():
        print(f"ERROR: CSV not found at {args.csv}")
        print("Did you extract the zip yet? Re-check the path.")
        sys.exit(1)
    if not Path(args.dicom_dir).exists():
        print(f"ERROR: DICOM folder not found at {args.dicom_dir}")
        sys.exit(1)

    # Set up output folder
    out_root = Path(args.out)
    images_dir = out_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {args.csv}...")
    df = pd.read_csv(args.csv)
    print(f"Total label rows: {len(df):,}")

    # The CSV has 6 rows per slice (one per hemorrhage subtype + 'any')
    # We only need the 'any' rows for binary detection
    df["sop"] = df["ID"].str.rsplit("_", n=1).str[0]
    df["subtype"] = df["ID"].str.rsplit("_", n=1).str[1]
    df = df[df["subtype"] == "any"][["sop", "Label"]].rename(columns={"Label": "label"})
    df = df.reset_index(drop=True)
    print(f"Slices ('any' rows): {len(df):,}")
    print(f"  Positive (hemorrhage): {df.label.sum():,}")
    print(f"  Negative (no bleed):   {(df.label == 0).sum():,}")

    # Sanity check — make sure we have enough of each class
    n_available_pos = int(df.label.sum())
    n_available_neg = int((df.label == 0).sum())
    if args.n_pos > n_available_pos:
        print(f"WARNING: requested {args.n_pos} positives but only {n_available_pos} available")
        args.n_pos = n_available_pos
    if args.n_neg > n_available_neg:
        print(f"WARNING: requested {args.n_neg} negatives but only {n_available_neg} available")
        args.n_neg = n_available_neg

    # Sample the balanced subset
    print(f"\nSampling {args.n_pos} positive + {args.n_neg} negative slices...")
    pos = df[df.label == 1].sample(n=args.n_pos, random_state=RANDOM_SEED)
    neg = df[df.label == 0].sample(n=args.n_neg, random_state=RANDOM_SEED)
    subset = pd.concat([pos, neg]).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    # Split into train/val/test (70/15/15), stratified so each split is balanced
    train_val, test = train_test_split(
        subset, test_size=0.15, stratify=subset.label, random_state=RANDOM_SEED
    )
    train, val = train_test_split(
        train_val, test_size=0.1765,  # 0.15 / 0.85 = ~17.65% of the 85% remaining
        stratify=train_val.label, random_state=RANDOM_SEED,
    )
    train["split"] = "train"
    val["split"] = "val"
    test["split"] = "test"
    subset = pd.concat([train, val, test]).reset_index(drop=True)

    print(f"  Train: {len(train):,}  Val: {len(val):,}  Test: {len(test):,}")

    # Convert each DICOM to PNG
    print(f"\nConverting DICOMs to PNGs (this will take ~30-60 minutes)...")
    rows = []
    failed = 0
    for r in tqdm(subset.itertuples(), total=len(subset), desc="DICOM->PNG"):
        sop = r.sop
        dcm_path = Path(args.dicom_dir) / f"{sop}.dcm"

        if not dcm_path.exists():
            failed += 1
            continue

        try:
            img = dicom_to_uint8(dcm_path)
        except Exception as e:
            print(f"\nSkipping {sop}: {e}")
            failed += 1
            continue

        out_png = images_dir / f"{sop}.png"
        cv2.imwrite(str(out_png), img)
        rows.append({"filename": f"{sop}.png", "label": r.label, "split": r.split})

    # Write the metadata CSV that the training script will read
    metadata = pd.DataFrame(rows)
    metadata.to_csv(out_root / "metadata.csv", index=False)

    print(f"\n{'='*50}")
    print(f"DONE!")
    print(f"  Successful conversions: {len(rows):,}")
    print(f"  Failed:                 {failed}")
    print(f"  PNGs saved to:          {images_dir}")
    print(f"  Metadata CSV:           {out_root / 'metadata.csv'}")
    print(f"\nClass balance in final dataset:")
    print(metadata.groupby(["split", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()