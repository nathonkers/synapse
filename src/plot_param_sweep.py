r"""
plot_param_sweep.py - Grafik hasil sweep parameter CLAHE (12 kombinasi clip x tile).

Menggantikan tabel 12 baris x 9 kolom dengan satu gambar, sehingga hemat halaman
dan pola antarkombinasi langsung terbaca.

KENAPA DIINDEKS KE BASIS YANG SAMA
  MSE bernilai ribuan, SSIM bernilai sekitar 0,36. Menaruhnya pada satu sumbu
  nilai mentah membuat metrik berskala kecil tidak terlihat, sedangkan memakai
  dua sumbu-y berbeda adalah kesalahan baca yang umum. Karena itu setiap metrik
  dinyatakan sebagai PERUBAHAN RELATIF terhadap kondisi tanpa enhancement,
  yaitu garis nol pada tiap panel. Dengan begitu kondisi "sebelum" dan "sesudah"
  tampil dalam satu grafik dan seluruh metrik dapat dibandingkan setara.

KENAPA PANEL TERPISAH, BUKAN BATANG BERWARNA-WARNI
  Enam warna yang berdampingan tidak dapat dibedakan secara andal oleh pembaca
  dengan defisiensi penglihatan warna, dan hilang sama sekali bila laporan
  dicetak hitam-putih. Identitas metrik karena itu dibawa oleh JUDUL PANEL,
  bukan oleh warna. Warna hanya dipakai untuk satu hal: menandai kombinasi
  yang diadopsi sistem.

ARAH PERBAIKAN
  MSE lebih baik bila menurun, metrik lain lebih baik bila meningkat. Arah itu
  dicantumkan pada judul tiap panel dan TIDAK diubah tandanya, agar angka pada
  grafik tetap sama dengan angka pada berkas hasil.

Contoh:
  py src/plot_param_sweep.py --params results/clahe_params/rsna_val_lokal/rsna_val_lokal_params.json
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Palet tervalidasi (light surface #fcfcfb): biru slot-1, oranye slot-2.
# Pasangan ini lolos seluruh gate: CVD dE 24,7 dan normal-vision dE 33,6.
BIRU = "#2a78d6"
ORANYE = "#eb6834"
TEKS = "#0b0b0b"
TEKS2 = "#52514e"
GRID = "#d8d7d2"
SURFACE = "#fcfcfb"

#: (kunci, judul panel, arah yang diinginkan, desimal)
PANEL = [
    ("mse", "MSE", "turun", 0),
    ("psnr", "PSNR (dB)", "naik", 2),
    ("ssim", "SSIM", "naik", 4),
    ("entropy", "Entropy", "naik", 3),
    ("cii", "CII", "naik", 3),
    ("sharpness", "Ketajaman", "naik", 0),
]


def rapi(v, nd):
    """Format angka gaya Indonesia."""
    return f"{v:,.{nd}f}".replace(",", "").replace(".", ",").replace("", ".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True,
                    help="JSON keluaran clahe_param_sweep.py")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lebar", type=float, default=6.9,
                    help="Lebar gambar dalam inci (default muat lebar teks A4).")
    args = ap.parse_args()

    d = json.loads(Path(args.params).read_text(encoding="utf-8"))
    kombinasi = d["kombinasi"]
    basis = d["baseline_tanpa_enhancement"]
    diadopsi = d.get("diadopsi") or {}
    ad_clip, ad_tile = diadopsi.get("clip"), diadopsi.get("tile")

    # Label ringkas satu baris supaya tidak bertabrakan: "2,0 / 8x8"
    label = [f"{rapi(c['clip'], 1)} / {c['tile'].replace('x', '×')}"
             for c in kombinasi]
    x = np.arange(len(kombinasi))
    sorot = [i for i, c in enumerate(kombinasi)
             if ad_clip is not None and c["clip"] == ad_clip and c["tile"] == ad_tile]

    # 2 kolom x 3 baris agar tiap panel cukup lebar untuk 12 label.
    fig, axes = plt.subplots(3, 2, figsize=(args.lebar, 8.9), sharex=True)
    fig.patch.set_facecolor(SURFACE)

    for ax, (kunci, judul, arah, nd) in zip(axes.ravel(), PANEL):
        ax.set_facecolor(SURFACE)
        b = basis.get(kunci)
        nilai = np.array([c[kunci] for c in kombinasi], dtype=float)
        persen = (np.zeros_like(nilai) if b is None or abs(b) < 1e-12
                  else (nilai - b) / abs(b) * 100.0)

        warna = [ORANYE if i in sorot else BIRU for i in range(len(nilai))]
        ax.bar(x, persen, color=warna, width=0.72, zorder=3)
        ax.axhline(0, color=TEKS2, lw=1.3, zorder=4)   # = tanpa enhancement

        # Nilai basis masuk ke JUDUL, bukan ke dalam bidang plot, supaya tidak
        # pernah menimpa batang.
        tajuk = f"{judul} — {arah} lebih baik"
        if b is not None:
            tajuk += chr(10) + f"tanpa enhancement = {rapi(b, nd)}"
        ax.set_title(tajuk, fontsize=8.5, color=TEKS, pad=5, loc="left",
                     linespacing=1.35)

        ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for sisi in ("top", "right"):
            ax.spines[sisi].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEKS2, labelsize=7.5)
        ax.set_ylabel("Perubahan (%)", fontsize=8, color=TEKS2)

        # Beri ruang di atas/bawah agar label langsung tidak terpotong.
        lo, hi = min(persen.min(), 0.0), max(persen.max(), 0.0)
        pad = max((hi - lo) * 0.18, 0.5)
        ax.set_ylim(lo - pad, hi + pad)

        # Label langsung HANYA pada kombinasi yang diadopsi.
        for i in sorot:
            naik = persen[i] >= 0
            ax.annotate(rapi(nilai[i], nd),
                        (x[i], persen[i] if naik else 0.0),
                        textcoords="offset points", xytext=(0, 5),
                        ha="center", fontsize=8.5, color=TEKS, fontweight="bold")

    for ax in axes[-1]:
        ax.set_xticks(x)
        ax.set_xticklabels(label, fontsize=7, color=TEKS2,
                           rotation=45, ha="right")

    fig.suptitle("Pengaruh Kombinasi Clip Limit dan Tile Grid Size\n"
                 "terhadap Kualitas Citra",
                 fontsize=11.5, color=TEKS, fontweight="bold", y=0.995)

    sub = (f"Sumbu-x: clip limit / tile grid size. Garis nol = kondisi tanpa "
           f"enhancement (n = {d['n_reference_images']} citra referensi).")
    if ad_clip is not None:
        sub += (f"\nBatang oranye = kombinasi yang diadopsi sistem "
                f"(clip {rapi(ad_clip, 1)}, tile {ad_tile.replace('x', '×')}); "
                f"angka di atasnya adalah nilai metrik sebenarnya.")
    fig.text(0.5, 0.951, sub, ha="center", va="top", fontsize=7.8, color=TEKS2)

    fig.tight_layout(rect=[0, 0, 1, 0.925])
    out = Path(args.out) if args.out else Path(args.params).with_name(
        Path(args.params).stem.replace("_params", "") + "_grafik.png")
    fig.savefig(out, dpi=220, facecolor=SURFACE)
    plt.close(fig)

    print(f"Grafik disimpan: {out}")
    print(f"  {len(kombinasi)} kombinasi x {len(PANEL)} metrik, lebar {args.lebar}in")
    if ad_clip is not None:
        print(f"  disorot: clip {ad_clip:g}, tile {ad_tile}")


if __name__ == "__main__":
    main()
