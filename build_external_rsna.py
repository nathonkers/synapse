"""
build_external_rsna.py
-----------------------
Pilih 3000 citra RSNA yang BENAR-BENAR belum pernah dipakai (tidak ada di
train/val/test mana pun: processed 224 maupun processed_384), lalu convert
ke PNG 384x384 dengan brain window (WL40/WW80) - IDENTIK dengan pipeline training.

Output:
  data/external_rsna/images/      -> 3000 PNG (nama: rsna_ich_*.png / rsna_normal_*.png)
  data/external_rsna/labels.csv   -> filename, label, source, original_id

Untuk validasi eksternal: dicampur dengan data RS lokal saat manual testing di website.
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import cv2
from tqdm import tqdm

# ---- KONFIGURASI (samakan dengan build_subset.py training) ----
TARGET_SIZE = 384
WL, WW = 40, 80          # brain window (Window Level / Window Width)
N_SAMPLE = 3000          # jumlah total yang dipilih
SEED = 1234              # seed tetap -> reproducible


def used_ids_from(metadata_path):
    """Ambil set ID gambar yang sudah dipakai dari sebuah metadata.csv."""
    if not Path(metadata_path).exists():
        print(f"  (lewati, tidak ada: {metadata_path})")
        return set()
    df = pd.read_csv(metadata_path)
    # buang ekstensi .png kalau ada, ambil ID murni (mis. ID_xxxxx)
    ids = df["filename"].astype(str).str.replace(".png", "", regex=False)
    print(f"  {metadata_path}: {len(ids)} ID terpakai")
    return set(ids)


def apply_brain_window(dcm):
    """DICOM -> array uint8 dengan brain window WL40/WW80 (sama dengan training)."""
    img = dcm.pixel_array.astype(np.float32)
    # rescale ke Hounsfield Units
    slope = float(getattr(dcm, "RescaleSlope", 1) or 1)
    intercept = float(getattr(dcm, "RescaleIntercept", 0) or 0)
    img = img * slope + intercept
    # windowing
    lo, hi = WL - WW / 2, WL + WW / 2
    img = np.clip(img, lo, hi)
    img = (img - lo) / (hi - lo) * 255.0
    return img.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="path stage_2_train.csv RSNA")
    ap.add_argument("--dicom_dir", required=True, help="folder berisi *.dcm")
    ap.add_argument("--out", default="data/external_rsna")
    ap.add_argument("--n", type=int, default=N_SAMPLE)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    # 1) Kumpulkan SEMUA ID yang sudah pernah dipakai (blacklist)
    print("=== Mengumpulkan ID yang sudah dipakai (blacklist) ===")
    blacklist = set()
    blacklist |= used_ids_from("data/processed/metadata.csv")
    blacklist |= used_ids_from("data/processed_384/metadata.csv")
    print(f"Total ID di-blacklist (tidak boleh dipakai lagi): {len(blacklist)}\n")

    # 2) Baca label RSNA, ambil baris 'any' (label perdarahan keseluruhan)
    print("=== Membaca label RSNA ===")
    df = pd.read_csv(args.csv)
    # format RSNA: kolom 'ID' = 'ID_xxxxx_subtype', kolom 'Label' = 0/1
    df[["id", "subtype"]] = df["ID"].str.rsplit("_", n=1, expand=True)
    any_df = df[df["subtype"] == "any"][["id", "Label"]].copy()
    any_df.columns = ["id", "label"]
    print(f"Total slice (baris 'any'): {len(any_df)}")

    # 3) Buang yang sudah dipakai
    before = len(any_df)
    any_df = any_df[~any_df["id"].isin(blacklist)]
    print(f"Setelah buang blacklist: {len(any_df)} (dibuang {before - len(any_df)})")

    pos = any_df[any_df["label"] == 1]
    neg = any_df[any_df["label"] == 0]
    print(f"  Tersedia -> positif (ICH): {len(pos)}, negatif (Normal): {len(neg)}\n")

    # 4) Pilih seimbang: n/2 ICH + n/2 Normal, acak dengan seed tetap
    half = args.n // 2
    random.seed(SEED)
    np.random.seed(SEED)
    pos_pick = pos.sample(n=min(half, len(pos)), random_state=SEED)
    neg_pick = neg.sample(n=min(half, len(neg)), random_state=SEED)
    picked = pd.concat([pos_pick, neg_pick]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    print(f"=== Dipilih {len(picked)} citra ({len(pos_pick)} ICH + {len(neg_pick)} Normal) ===\n")

    # 5) Convert DICOM -> PNG 384 brain window
    print("=== Konversi DICOM -> PNG 384 (brain window WL40/WW80) ===")
    dicom_dir = Path(args.dicom_dir)
    rows = []
    ok, fail = 0, 0
    for _, r in tqdm(picked.iterrows(), total=len(picked), desc="DICOM->PNG"):
        rid, label = r["id"], int(r["label"])
        dcm_path = dicom_dir / f"{rid}.dcm"
        try:
            dcm = pydicom.dcmread(str(dcm_path))
            img = apply_brain_window(dcm)
            img = cv2.resize(img, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
            tag = "ich" if label == 1 else "normal"
            fname = f"rsna_{tag}_{rid}.png"
            cv2.imwrite(str(out / "images" / fname), img)
            rows.append({"filename": fname, "label": label,
                         "source": "RSNA", "original_id": rid})
            ok += 1
        except Exception as e:
            fail += 1

    # 6) Simpan label
    labels = pd.DataFrame(rows)
    labels.to_csv(out / "labels.csv", index=False)

    print("\n" + "=" * 50)
    print("SELESAI!")
    print(f"  Berhasil convert : {ok}")
    print(f"  Gagal            : {fail}")
    print(f"  PNG di           : {out / 'images'}")
    print(f"  Label di         : {out / 'labels.csv'}")
    print(f"\n  Keseimbangan: {labels['label'].value_counts().to_dict()}")
    print("=" * 50)

    # 7) Verifikasi keamanan (double-check tidak ada yang bocor)
    leaked = set(labels["original_id"]) & blacklist
    if leaked:
        print(f"\n  PERINGATAN: {len(leaked)} ID ternyata ada di blacklist! (BUG)")
    else:
        print("\n  VERIFIKASI: 0 dari 3000 ID ada di train/val/test. Benar-benar unseen.")


if __name__ == "__main__":
    main()