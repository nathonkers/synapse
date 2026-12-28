"""
Dataset class for the Synapse ICH detection model.

For each image, this class:
  1. Loads the PNG from disk
  2. Runs the quality gate (decides if CLAHE is needed)
  3. Applies CLAHE if needed (Stage 1 of pipeline)
  4. Converts grayscale -> 3-channel (MobileNetV4 expects RGB)
  5. Applies augmentations (random flip, rotation, etc.) during training
  6. Normalizes pixel values for the model

CLAHE modes (controlled from train.py / eval_ablation.py):
  - clahe_all=True       -> apply CLAHE to EVERY image (ablation: Model B)
  - use_clahe_gate=True  -> apply CLAHE only to low-quality images (deployed gate)
  - he_all=True          -> apply global HE to EVERY image (Model HE)
  - both False           -> never apply CLAHE (baseline: Model A)
"""

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from quality_gate import is_low_quality
from clahe import apply_clahe


def build_transforms(img_size, mean, std, train):
    """
    Augmentations for training and validation.

    For CT brain scans:
      - Horizontal flip is OK (left/right brain looks similar)
      - VERTICAL flip is NOT OK (cranial vs caudal matters!)
      - 90-degree rotations are NOT OK
      - Small rotations (+/- 10 degrees) are fine
      - Mild brightness/contrast jitter is OK but kept small
        so we don't undo what CLAHE just added
    """
    if train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Affine(
                rotate=(-10, 10),
                translate_percent=(0.0, 0.05),
                scale=(0.95, 1.05),
                p=0.5,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.10,
                contrast_limit=0.10,
                p=0.3,
            ),
            A.GaussNoise(var_limit=(0, 5.0), p=0.2),
            A.Resize(img_size, img_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])
    # Validation/test: no augmentation, just resize and normalize
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])


class ICHDataset(Dataset):
    """Loads PNG images, runs quality gate + CLAHE, returns tensors."""

    def __init__(self, csv_path, image_dir, split, img_size, mean, std,
                 use_clahe_gate=True, clahe_all=False, train=False, he_all=False):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.use_clahe_gate = use_clahe_gate
        self.clahe_all = clahe_all
        self.he_all = he_all
        self.transform = build_transforms(img_size, mean, std, train)

        if len(self.df) == 0:
            raise ValueError(f"No samples found for split='{split}' in {csv_path}")

        print(f"  ICHDataset[{split}]: {len(self.df):,} samples "
              f"({(self.df.label == 1).sum()} positive)")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.image_dir / row["filename"]

        # Load grayscale PNG (uint8, shape: HxW)
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")

        # ===== STAGE 1: QUALITY GATE + CLAHE =====
        clahe_applied = False
        if self.he_all:
            # Model HE: sama seperti Model B, tetapi CLAHE diganti HE global.
            img = cv2.equalizeHist(img)
        elif self.clahe_all:
            # Ablation mode (Model B): apply CLAHE to EVERY image, no gate.
            img = apply_clahe(img)
            clahe_applied = True
        elif self.use_clahe_gate and is_low_quality(img):
            # Deployed gate: CLAHE only on low-quality images.
            img = apply_clahe(img)
            clahe_applied = True

        # Convert grayscale (HxW) -> 3-channel (HxWx3) for ImageNet pretrained models
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        # Apply augmentations / normalization
        sample = self.transform(image=img)

        return {
            "image": sample["image"],       # tensor (3, H, W)
            "label": torch.tensor(row["label"], dtype=torch.float32),
            "clahe_applied": torch.tensor(clahe_applied, dtype=torch.bool),
            "filename": row["filename"],
        }


# ---------- Self-test ----------
if __name__ == "__main__":
    print("Self-test of ICHDataset...")
    print("(This will fail if you haven't run build_subset.py yet -- that's OK.)")

    try:
        ds = ICHDataset(
            csv_path="data/processed/metadata.csv",
            image_dir="data/processed/images",
            split="train",
            img_size=224,
            mean=(0.485, 0.456, 0.406),  # ImageNet defaults; real values come from model.py
            std=(0.229, 0.224, 0.225),
            use_clahe_gate=True,
            train=True,
        )
        sample = ds[0]
        print(f"\nFirst sample:")
        print(f"  image tensor shape: {sample['image'].shape}")
        print(f"  image dtype:        {sample['image'].dtype}")
        print(f"  label:              {sample['label'].item()}")
        print(f"  clahe applied:      {sample['clahe_applied'].item()}")
        print(f"  filename:           {sample['filename']}")
        print("\nDataset class is working correctly!")
    except FileNotFoundError as e:
        print(f"\nSkipping self-test: {e}")
        print("Run build_subset.py first, then try this self-test again.")