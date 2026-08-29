r"""
plot_per_tingkat.py - Grafik pengganti tabel PSNR/SSIM per tingkat degradasi.

DUA PANEL, BUKAN SATU
  PSNR bersatuan desibel dengan nilai belasan sampai dua puluhan, sedangkan
  SSIM tidak bersatuan dengan nilai sekitar 0,3. Menaruh keduanya pada satu
  sumbu membuat SSIM rata di dasar grafik, sedangkan memakai dua sumbu-y
  berbeda adalah sumber salah baca yang umum. Karena itu masing-masing metrik
  memperoleh panelnya sendiri.

BATANG DIMULAI DARI NOL
  Panjang batang menyatakan besaran, sehingga sumbu tidak dipotong. Karena
  selisih antarkondisi kecil, nilai tiap batang ditulis langsung supaya angka
  tetap terbaca tanpa perlu mengira-ngira dari tinggi batang.

Contoh:
  py src/plot_per_tingkat.py \
      --csv results/clahe_final/rsna_test_lokal/rsna_test_lokal_per_tingkat.csv \
      --out gambar_laporan/Gambar_4-5_psnr_ssim_per_tingkat.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Slot 1-2 palet kategorikal; lolos seluruh gate (CVD dE 24,7, normal dE 33,6).
SEBELUM = "#2a78d6"
SESUDAH = "#eb6834"
TEKS = "#0b0b0b"
TEKS2 = "#52514e"
GRID = "#d8d7d2"
SURFACE = "#fcfcfb"

#: (awalan kolom, judul panel, label sumbu-y, desimal)
PANEL = [
    ("psnr", "A. PSNR", "PSNR (dB)", 2),
    ("ssim", "B. SSIM", "SSIM", 4),
]


def rapi(v, nd):
    return f"{v:.{nd}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lebar", type=float, default=6.9)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    label = list(df["label"])
    x = np.arange(len(df))
    lbr = 0.30

    fig, axes = plt.subplots(1, 2, figsize=(args.lebar, 3.4))
    fig.patch.set_facecolor(SURFACE)

    for ax, (kol, judul, sumbu_y, nd) in zip(axes, PANEL):
        ax.set_facecolor(SURFACE)
        seb = df[f"{kol}_sebelum"].to_numpy(dtype=float)
        ses = df[f"{kol}_sesudah"].to_numpy(dtype=float)

        b1 = ax.bar(x - lbr / 2 - 0.035, seb, lbr, color=SEBELUM,
                    label="Sebelum CLAHE", zorder=3)
        b2 = ax.bar(x + lbr / 2 + 0.035, ses, lbr, color=SESUDAH,
                    label="Sesudah CLAHE", zorder=3)

        # Angka ditulis pada tiap batang karena tabelnya dihapus dan selisih
        # antarkondisi terlalu kecil untuk dibaca dari tinggi batang saja.
        for batang, nilai in ((b1, seb), (b2, ses)):
            for r, v in zip(batang, nilai):
                ax.annotate(rapi(v, nd), (r.get_x() + r.get_width() / 2, v),
                            textcoords="offset points", xytext=(0, 3),
                            ha="center", fontsize=6.5, color=TEKS)

        ax.set_ylim(0, max(seb.max(), ses.max()) * 1.20)
        ax.set_xticks(x)
        ax.set_xticklabels(label, fontsize=8.5, color=TEKS)
        ax.set_ylabel(sumbu_y, fontsize=8.5, color=TEKS2)
        ax.set_title(judul, fontsize=9.5, color=TEKS, fontweight="bold",
                     loc="left", pad=6)

        ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for sisi in ("top", "right"):
            ax.spines[sisi].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEKS2, labelsize=8)
        if kol == "ssim":
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                lambda v, _: f"{v:.2f}".replace(".", ",")))

    pegangan, teks = axes[0].get_legend_handles_labels()
    leg = fig.legend(pegangan, teks, loc="lower center", ncol=2, frameon=False,
                     fontsize=8.5, bbox_to_anchor=(0.5, -0.015),
                     handletextpad=0.4, columnspacing=1.8)
    for t in leg.get_texts():
        t.set_color(TEKS2)

    fig.suptitle("PSNR dan SSIM Sebelum dan Sesudah CLAHE "
                 "pada Tiga Tingkat Degradasi",
                 fontsize=10.5, color=TEKS, fontweight="bold", y=0.99)

    fig.tight_layout(rect=[0, 0.07, 1, 0.955])
    fig.savefig(Path(args.out), dpi=220, facecolor=SURFACE)
    plt.close(fig)

    print(f"Grafik disimpan: {args.out}")
    for _, r in df.iterrows():
        print(f"  {r['label']:<8} PSNR {r['psnr_sebelum']:.2f} -> "
              f"{r['psnr_sesudah']:.2f}   SSIM {r['ssim_sebelum']:.4f} -> "
              f"{r['ssim_sesudah']:.4f}")


if __name__ == "__main__":
    main()
