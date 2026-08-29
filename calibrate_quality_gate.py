"""
calibrate_quality_gate.py
-------------------------
Kalibrasi threshold quality gate BERBASIS DATA dari citra RS lokal.
Mengukur distribusi blur (variance of Laplacian) & kontras (std dev),
lalu menampilkan kandidat threshold di beberapa persentil sekaligus
(p10, p25/Q1, median, mean) supaya bisa dipilih dengan melihat data nyata.

Dasar ilmiah threshold:
  - blur: variance of Laplacian (Pech-Pacheco et al. 2000)
  - kontras: standar deviasi intensitas (Gonzalez & Woods, Digital Image Processing)
  - threshold persentil/kuartil: prinsip IQR/kuartil (Tukey 1977, Exploratory Data Analysis)

Output:
  - tabel statistik + kandidat threshold
  - histogram blur & kontras dengan garis tiap kandidat -> results/quality_calib/
  - contoh citra di sekitar p10 & p25 (untuk validasi visual) -> results/quality_calib/samples/
"""
import argparse
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def metrics_for_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    blur = float(cv2.Laplacian(img, cv2.CV_64F).var())
    contrast = float(img.std())
    return blur, contrast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rs_dir", default=r"F:\CT SCAN ONLY\DATASET_RS\images")
    ap.add_argument("--out", default="results/quality_calib")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "samples").mkdir(parents=True, exist_ok=True)

    exts = (".png", ".jpg", ".jpeg")
    files = [p for p in Path(args.rs_dir).rglob("*") if p.suffix.lower() in exts]
    print(f"Mengukur {len(files)} citra RS lokal...\n")

    blurs, contrasts, paths = [], [], []
    for f in files:
        m = metrics_for_image(f)
        if m:
            blurs.append(m[0]); contrasts.append(m[1]); paths.append(f)

    blurs = np.array(blurs)
    contrasts = np.array(contrasts)
    print(f"Berhasil diukur: {len(blurs)} citra\n")

    # ---- statistik & kandidat threshold ----
    def stats_line(name, arr):
        print(f"=== {name} ===")
        print(f"  mean   = {arr.mean():8.2f}")
        print(f"  std    = {arr.std():8.2f}")
        print(f"  min    = {arr.min():8.2f}   max = {arr.max():8.2f}")
        print(f"  --- KANDIDAT THRESHOLD ---")
        print(f"  p10        = {np.percentile(arr,10):8.2f}   (menandai ~10% terbawah)")
        print(f"  p25 (Q1)   = {np.percentile(arr,25):8.2f}   (menandai ~25% terbawah) <- backing Tukey/IQR")
        print(f"  median p50 = {np.percentile(arr,50):8.2f}   (menandai ~50%)")
        print(f"  mean       = {arr.mean():8.2f}   (menandai ~50%, kurang disarankan)")
        print()

    stats_line("BLUR (variance of Laplacian)", blurs)
    stats_line("KONTRAS (standar deviasi)", contrasts)

    # ---- berapa citra ter-flag pada tiap kombinasi (blur<t ATAU kontras<t) ----
    print("=== Simulasi: berapa % citra ter-flag 'perlu CLAHE' ===")
    print("    (logika: blur < threshold_blur ATAU kontras < threshold_kontras)\n")
    for pct in [10, 25, 50]:
        bt = np.percentile(blurs, pct)
        ct = np.percentile(contrasts, pct)
        flagged = np.sum((blurs < bt) | (contrasts < ct))
        print(f"  p{pct}: blur<{bt:.1f} ATAU kontras<{ct:.1f}  ->  {flagged} citra ter-flag "
              f"({flagged/len(blurs)*100:.1f}%)")
    print()

    # ---- histogram dengan garis kandidat ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, arr, title in zip(axes, [blurs, contrasts], ["Blur (var of Laplacian)", "Kontras (std dev)"]):
        ax.hist(arr, bins=50, color="steelblue", alpha=0.75)
        for pct, color, ls in [(10, "red", "-"), (25, "orange", "--"), (50, "green", ":")]:
            v = np.percentile(arr, pct)
            ax.axvline(v, color=color, linestyle=ls, linewidth=1.8,
                       label=f"p{pct} = {v:.1f}")
        ax.set_title(title); ax.set_xlabel("nilai"); ax.set_ylabel("jumlah citra")
        ax.legend()
    fig.suptitle("Distribusi Kualitas Citra RS Lokal + Kandidat Threshold", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out / "distribution.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Histogram disimpan: {out / 'distribution.png'}")

    # ---- contoh citra untuk validasi visual (sekitar p10 & p25 blur) ----
    order = np.argsort(blurs)  # urut dari paling buram
    def save_samples(idx_list, tag):
        for rank, i in enumerate(idx_list):
            src = paths[i]
            dst = out / "samples" / f"{tag}_{rank+1}_blur{blurs[i]:.0f}_cont{contrasts[i]:.0f}{src.suffix}"
            shutil.copy2(src, dst)

    n = len(order)
    save_samples(order[:3], "01_paling_buram")              # 3 terburam
    save_samples(order[int(n*0.10)-1:int(n*0.10)+2], "02_sekitar_p10")
    save_samples(order[int(n*0.25)-1:int(n*0.25)+2], "03_sekitar_p25")
    save_samples(order[int(n*0.50)-1:int(n*0.50)+2], "04_sekitar_median")
    save_samples(order[-3:], "05_paling_tajam")             # 3 tertajam
    print(f"Contoh citra (validasi visual) disimpan: {out / 'samples'}")
    print("  -> Buka folder itu. Bandingkan citra 'paling_buram'/'p10' vs 'p25'/'median'.")
    print("  -> Pilih threshold di titik di mana citra MULAI terlihat layak di-CLAHE.")

    print("\n" + "=" * 60)
    print("LANGKAH SELANJUTNYA:")
    print("  1. Lihat angka p10/p25 di atas + histogram + contoh citra")
    print("  2. Putuskan threshold (rekomendasi: p25/Q1 - punya backing Tukey)")
    print("  3. Kabari Claude angka pilihanmu -> update quality_gate.py")
    print("=" * 60)


if __name__ == "__main__":
    main()