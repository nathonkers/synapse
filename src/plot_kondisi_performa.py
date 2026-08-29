r"""
plot_kondisi_performa.py - Grafik pengganti Tabel "Performa MobileNetV4 pada
Berbagai Kondisi Citra".

KENAPA TITIK, BUKAN BATANG BERKELOMPOK
  Seluruh nilai berada pada rentang 0,81 sampai 0,96. Batang harus diukur dari
  nol, sehingga selisih antarkondisi yang hanya sekitar 0,03 akan tampak
  sebagai 3% tinggi batang, yaitu praktis tidak terlihat, dan grafik justru
  menyimpulkan ketiga kondisi sama saja. Memotong sumbu batang bukan jalan
  keluar karena panjang batang lalu tidak lagi sebanding dengan nilainya.
  Penanda titik tidak menyatakan besaran lewat panjang, sehingga sumbu boleh
  dimulai dari 0,80 dan selisih antarkondisi menjadi terbaca tanpa menyesatkan.

  Baris penghubung abu-abu pada tiap metrik hanya menuntun mata dari nilai
  terendah ke tertinggi; garis itu bukan data.

KENAPA RECALL TIDAK DITAMPILKAN
  Pada data ini recall bernilai persis sama dengan sensitivity untuk ketiga
  kondisi, sehingga menampilkan keduanya hanya menggandakan baris yang sama.

Contoh:
  py src/plot_kondisi_performa.py \
      --csv results/stage2_kondisi/rsna_test_lokal/rsna_test_lokal_performa.csv \
      --out gambar_laporan/Gambar_4-6_performa_tiga_kondisi.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Slot 1-3 palet kategorikal. Trio ini lolos gate all-pairs pada light surface:
# CVD dE 9,2 dan normal-vision dE 24,0.
WARNA = {"kontrol": "#2a78d6", "degradasi": "#eb6834", "clahe": "#1baf7a"}
TEKS = "#0b0b0b"
TEKS2 = "#52514e"
GRID = "#d8d7d2"
SURFACE = "#fcfcfb"

#: (kolom csv, nama pada sumbu). Recall sengaja tidak diikutkan karena
#: nilainya identik dengan sensitivity.
METRIK = [
    ("accuracy", "Accuracy"),
    ("sensitivity", "Sensitivity"),
    ("specificity", "Specificity"),
    ("precision", "Precision"),
    ("f1", "F1-score"),
    ("auc", "AUC"),
    ("auprc", "AUPRC"),
]

#: urutan seri = urutan cerita: kondisi acuan, kondisi rusak, kondisi setelah
#: diperbaiki.
SERI = [
    ("kontrol", "Citra berkualitas baik"),
    ("degradasi", "Citra rendah tanpa CLAHE"),
    ("clahe", "Citra rendah setelah CLAHE"),
]


def rapi(v):
    return f"{v:.4f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lebar", type=float, default=6.9)
    args = ap.parse_args()

    df = pd.read_csv(args.csv).set_index("key")
    nilai = {k: df.loc[k] for k, _ in SERI}

    fig, ax = plt.subplots(figsize=(args.lebar, 3.9))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # Metrik pertama ditaruh paling atas, karena sumbu-y matplotlib naik.
    baris = list(reversed(METRIK))

    for i, (kol, _) in enumerate(baris):
        titik = [float(nilai[k][kol]) for k, _ in SERI]
        # Penuntun mata dari nilai terendah ke tertinggi; bukan data.
        ax.plot([min(titik), max(titik)], [i, i], color=GRID, lw=1.6,
                zorder=2, solid_capstyle="round")

    for k, label in SERI:
        xs = [float(nilai[k][kol]) for kol, _ in baris]
        ax.scatter(xs, range(len(baris)), s=62, color=WARNA[k], label=label,
                   zorder=4, edgecolors=SURFACE, linewidths=1.6)

    # Nilai ditulis hanya untuk kondisi setelah CLAHE. Selain menonjolkan hasil
    # yang dibahas, ini memenuhi syarat relief karena warna aqua berada di
    # bawah rasio kontras 3:1 terhadap latar terang.
    for i, (kol, _) in enumerate(baris):
        v = float(nilai["clahe"][kol])
        ax.annotate(rapi(v), (v, i), textcoords="offset points",
                    xytext=(0, 11), ha="center", fontsize=7.5,
                    color=TEKS, fontweight="bold")

    ax.set_yticks(range(len(baris)))
    ax.set_yticklabels([n for _, n in baris], fontsize=9, color=TEKS)
    ax.tick_params(colors=TEKS2, labelsize=8)
    ax.set_xlabel("Nilai metrik", fontsize=8.5, color=TEKS2)

    semua = [float(nilai[k][kol]) for k, _ in SERI for kol, _ in METRIK]
    ax.set_xlim(min(semua) - 0.02, max(semua) + 0.025)
    ax.set_ylim(-0.7, len(baris) - 0.25)

    # Pemisah desimal koma, mengikuti kaidah penulisan angka pada laporan.
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))

    ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for sisi in ("top", "right", "left"):
        ax.spines[sisi].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=3,
                    frameon=False, fontsize=8, handletextpad=0.35,
                    columnspacing=1.4)
    for t in leg.get_texts():
        t.set_color(TEKS2)

    ax.set_title("Performa MobileNetV4 pada Tiga Kondisi Citra",
                 fontsize=11, color=TEKS, fontweight="bold", loc="left", pad=24)
    ax.text(0, 1.045,
            "Sumbu dimulai dari 0,80 agar selisih antarkondisi terbaca; "
            "angka yang tertera adalah nilai setelah CLAHE.",
            transform=ax.transAxes, fontsize=7.8, color=TEKS2, va="bottom")

    fig.tight_layout()
    fig.savefig(Path(args.out), dpi=220, facecolor=SURFACE)
    plt.close(fig)

    print(f"Grafik disimpan: {args.out}")
    for kol, nama in METRIK:
        vs = "  ".join(f"{k}={float(nilai[k][kol]):.4f}" for k, _ in SERI)
        print(f"  {nama:<12} {vs}")


if __name__ == "__main__":
    main()
