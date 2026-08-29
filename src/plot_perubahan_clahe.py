r"""
plot_perubahan_clahe.py - Grafik pengganti Tabel "Perubahan Kualitas Sebelum
dan Sesudah CLAHE".

KENAPA PERSENTASE, BUKAN NILAI MENTAH
  MSE bernilai ribuan sedangkan SSIM bernilai sekitar 0,35. Pada satu sumbu
  nilai mentah, batang SSIM akan tampak rata dan tidak terbaca. Perubahan
  persentase menyamakan satuan keenam metrik sehingga cukup satu sumbu.

KENAPA SATU WARNA UNTUK SEMUA BATANG
  MSE membaik bila MENURUN, lima metrik lain membaik bila MENINGKAT. Bila
  batang diwarnai menurut tanda (mis. merah untuk negatif), MSE akan terbaca
  sebagai kemunduran padahal justru perbaikan. Karena itu warnanya tunggal dan
  arah MSE dijelaskan pada subjudul.

Contoh:
  py src/plot_perubahan_clahe.py \
      --csv results/clahe_final/rsna_test_lokal/rsna_test_lokal_perubahan.csv
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Palet tervalidasi (light surface #fcfcfb).
BIRU = "#2a78d6"
TEKS = "#0b0b0b"
TEKS2 = "#52514e"
GRID = "#d8d7d2"
SURFACE = "#fcfcfb"


def rapi(v, nd):
    """Format angka gaya Indonesia: titik ribuan, koma desimal."""
    s = f"{v:,.{nd}f}"
    return s.replace(",", "\x01").replace(".", ",").replace("\x01", ".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True,
                    help="<tag>_perubahan.csv keluaran clahe_final_eval.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lebar", type=float, default=6.9)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    # Urutkan menaik supaya batang terpanjang berada di atas saat digambar
    # sebagai barh (sumbu-y matplotlib naik ke atas).
    df = df.sort_values("perubahan_persen").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(args.lebar, 3.2))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    y = range(len(df))
    ax.barh(y, df["perubahan_persen"], color=BIRU, height=0.62, zorder=3)
    ax.axvline(0, color=TEKS2, lw=1.3, zorder=4)   # = kondisi sebelum CLAHE

    ax.set_yticks(list(y))
    ax.set_yticklabels(df["metrik"], fontsize=9, color=TEKS)
    ax.tick_params(colors=TEKS2, labelsize=8)
    ax.set_xlabel("Perubahan terhadap kondisi sebelum CLAHE (%)",
                  fontsize=8.5, color=TEKS2)

    ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for sisi in ("top", "right", "left"):
        ax.spines[sisi].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    # Ruang di kedua sisi supaya label nilai tidak terpotong.
    lo = min(df["perubahan_persen"].min(), 0.0)
    hi = max(df["perubahan_persen"].max(), 0.0)
    span = hi - lo
    ax.set_xlim(lo - span * 0.34, hi + span * 0.18)

    # Label langsung pada tiap batang: tabelnya dihapus, jadi angkanya harus
    # tetap terbaca dari grafik.
    for i, v in enumerate(df["perubahan_persen"]):
        di_kanan = v >= 0
        ax.annotate(f"{'+' if di_kanan else '−'}{rapi(abs(v), 2)}%",
                    (v, i), textcoords="offset points",
                    xytext=(6 if di_kanan else -6, 0),
                    va="center", ha="left" if di_kanan else "right",
                    fontsize=8.5, color=TEKS, fontweight="bold")

    ax.set_title("Perubahan Kualitas Citra Sebelum dan Sesudah CLAHE",
                 fontsize=11, color=TEKS, fontweight="bold", loc="left", pad=26)
    ax.text(0, 1.035, "Keenam metrik membaik. MSE membaik ketika menurun, "
                      "lima metrik lainnya membaik ketika meningkat.",
            transform=ax.transAxes, fontsize=7.8, color=TEKS2, va="bottom")

    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out, dpi=220, facecolor=SURFACE)
    plt.close(fig)
    print(f"Grafik disimpan: {out}")
    for _, r in df.iterrows():
        print(f"  {r['metrik']:<10} {r['perubahan_persen']:+8.2f}%")


if __name__ == "__main__":
    main()
