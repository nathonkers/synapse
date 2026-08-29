"""
compare_image_quality.py
------------------------
Bandingkan distribusi KUALITAS CITRA antara dua sumber (RSNA vs RS lokal),
untuk memutuskan apakah aman dikalibrasi bersama atau harus terpisah.

Mengukur 3 metrik per citra:
  1. blur     -> variance of Laplacian (tinggi = tajam, rendah = buram)
  2. contrast -> standar deviasi intensitas (tinggi = kontras baik)
  3. entropy  -> Shannon entropy (kekayaan informasi)

Output:
  - statistik (mean, std, median, persentil) tiap metrik per sumber
  - verdict objektif "mirip / berbeda" per metrik
  - histogram perbandingan -> results/quality_compare/comparison.png
"""
import argparse
from pathlib import Path
import random

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def shannon_entropy(gray):
    """Entropy Shannon dari histogram intensitas (0-255)."""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    p = hist / (hist.sum() + 1e-12)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def metrics_for_image(path):
    """Hitung blur, contrast, entropy untuk satu citra grayscale."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    blur = float(cv2.Laplacian(img, cv2.CV_64F).var())
    contrast = float(img.std())
    entropy = shannon_entropy(img)
    return {"blur": blur, "contrast": contrast, "entropy": entropy}


def collect(folder, limit, seed=42):
    """Ambil metrik dari sampel citra di sebuah folder (rekursif)."""
    exts = (".png", ".jpg", ".jpeg")
    files = [p for p in Path(folder).rglob("*") if p.suffix.lower() in exts]
    random.seed(seed)
    random.shuffle(files)
    files = files[:limit]
    rows = {"blur": [], "contrast": [], "entropy": []}
    used = 0
    for f in files:
        m = metrics_for_image(f)
        if m:
            for k in rows:
                rows[k].append(m[k])
            used += 1
    return {k: np.array(v) for k, v in rows.items()}, used


def summarize(name, data):
    print(f"\n=== {name} ===")
    for metric in ["blur", "contrast", "entropy"]:
        a = data[metric]
        print(f"  {metric:9s}: mean={a.mean():8.2f}  std={a.std():7.2f}  "
              f"median={np.median(a):8.2f}  p10={np.percentile(a,10):8.2f}  "
              f"p90={np.percentile(a,90):8.2f}")


def verdict(a, b, metric):
    """Verdict objektif kemiripan: selisih mean relatif terhadap pooled std."""
    ma, mb = a.mean(), b.mean()
    pooled_std = np.sqrt((a.var() + b.var()) / 2) + 1e-9
    # Cohen's d: selisih mean dalam satuan standar deviasi
    d = abs(ma - mb) / pooled_std
    rel = abs(ma - mb) / (abs(ma) + 1e-9) * 100  # selisih relatif %
    if d < 0.2:
        label = "SANGAT MIRIP"
    elif d < 0.5:
        label = "MIRIP"
    elif d < 0.8:
        label = "AGAK BERBEDA"
    else:
        label = "BERBEDA JAUH"
    return d, rel, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rsna_dir", default="data/external_rsna/images")
    ap.add_argument("--rs_dir", default=r"F:\CT SCAN ONLY\DATASET_RS\images")
    ap.add_argument("--limit", type=int, default=600,
                    help="jumlah citra per sumber yang disampel (biar adil & cepat)")
    ap.add_argument("--out", default="results/quality_compare")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Menyampel maks {args.limit} citra per sumber...")
    rsna, n1 = collect(args.rsna_dir, args.limit)
    rs, n2 = collect(args.rs_dir, args.limit)
    print(f"  RSNA : {n1} citra terbaca")
    print(f"  RS   : {n2} citra terbaca")

    if n1 == 0 or n2 == 0:
        print("\nERROR: salah satu folder kosong / tidak terbaca. Cek path.")
        return

    summarize("RSNA (data terproses)", rsna)
    summarize("RS LOKAL (data dunia nyata)", rs)

    # Verdict per metrik
    print("\n" + "=" * 60)
    print("VERDICT KEMIRIPAN (Cohen's d: <0.2 sangat mirip, >0.8 berbeda jauh)")
    print("=" * 60)
    any_diff = False
    for metric in ["blur", "contrast", "entropy"]:
        d, rel, label = verdict(rsna[metric], rs[metric], metric)
        flag = "" if d < 0.5 else "  <-- berbeda"
        print(f"  {metric:9s}: d={d:5.2f}  selisih_mean={rel:5.1f}%  -> {label}{flag}")
        if d >= 0.5 and metric in ("blur", "contrast"):
            any_diff = True

    print("\n" + "-" * 60)
    if any_diff:
        print("KESIMPULAN: Blur/kontras BERBEDA signifikan antar sumber.")
        print(">>> Kalibrasi quality gate sebaiknya pakai RS LOKAL SAJA")
        print("    (karena gate akan menilai citra dunia nyata seperti RS).")
    else:
        print("KESIMPULAN: Blur/kontras cukup mirip antar sumber.")
        print(">>> Boleh kalibrasi gabungan, ATAU tetap RS lokal saja (lebih relevan).")
    print("-" * 60)

    # Histogram perbandingan
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ["blur", "contrast", "entropy"]):
        ax.hist(rsna[metric], bins=40, alpha=0.6, label="RSNA", color="teal", density=True)
        ax.hist(rs[metric], bins=40, alpha=0.6, label="RS lokal", color="coral", density=True)
        ax.set_title(metric)
        ax.set_xlabel("nilai"); ax.set_ylabel("kepadatan")
        ax.legend()
    fig.suptitle("Perbandingan Distribusi Kualitas Citra: RSNA vs RS Lokal", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out / "comparison.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\nHistogram disimpan: {out / 'comparison.png'}")
    print("Buka gambar itu untuk lihat sebaran visualnya.")


if __name__ == "__main__":
    main()