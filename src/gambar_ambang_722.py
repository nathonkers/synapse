r"""
gambar_ambang_722.py - Dua gambar naskah untuk gate kontras 72,2 (gambar lama tidak disentuh).

  1. Gambar_4-2_distribusi_kualitas_citra_722.png : sensus 40.000 citra RSNA, ambang 72,2
  2. Gambar_4-4_penentuan_ambang_722.png          : penentuan ambang di 1.318 pasien VALIDASI

Hanya membaca hasil yang sudah ada; tidak ada inferensi dan tidak menyentuh data uji per pasien.
CARA PAKAI (dari akar repo):  py src/gambar_ambang_722.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from quality_gate import BLUR_THRESHOLD, CONTRAST_THRESHOLD, NOISE_THRESHOLD

BIRU, MERAH, TINTA, ABU = "#2a78d6", "#c93636", "#222222", "#6b6b6b"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": ABU, "text.color": TINTA, "axes.labelcolor": TINTA})


def kom(x, n):
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def ribu(x, _=None):
    return f"{int(x):,}".replace(",", ".")


# ---------- 1. distribusi kualitas ----------
d = pd.read_csv("results/quality_census/rsna_40k/rsna_40k_per_image.csv")
k, b, n = d.contrast < CONTRAST_THRESHOLD, d.sharpness < BLUR_THRESHOLD, d.noise > NOISE_THRESHOLD
jml = k.astype(int) + b + n
for nama, m in (("kualitas baik", jml == 0), ("kontras rendah", k & (jml == 1)), ("blur berat", b & (jml == 1)),
                ("noise berlebih", n & (jml == 1)), ("kombinasi", jml > 1), ("dirutekan ke CLAHE", k | b)):
    print(f"{nama:20s} {m.sum():6d}  {100 * m.mean():.2f}%")
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.1))
for a, kol, judul, sumbu, t, des, ket in (
        (ax[0], "contrast", "Kontras", "standar deviasi intensitas", CONTRAST_THRESHOLD, 1, "di bawahnya: kontras rendah"),
        (ax[1], "sharpness", "Ketajaman", "variance of Laplacian", BLUR_THRESHOLD, 0, "di bawahnya: buram"),
        (ax[2], "noise", "Noise", "sigma (median wavelet Haar)", NOISE_THRESHOLD, 2, "di atasnya: noise berlebih")):
    atas = 4000 if kol == "sharpness" else (2.0 if kol == "noise" else d[kol].max())
    a.hist(d[kol].clip(upper=atas), bins=60, range=(0, atas), color=BIRU, edgecolor="white", linewidth=.3)
    a.axvline(t, color=MERAH, ls="--", lw=1.8, label=f"ambang {kom(t, des)}\n({ket})")
    a.set(title=judul, xlabel=sumbu, ylabel="jumlah citra"); a.yaxis.set_major_formatter(FuncFormatter(ribu))
    a.set_ylim(0, a.get_ylim()[1] * 1.3); a.legend(frameon=True, framealpha=1, edgecolor="none", fontsize=9, loc="upper left" if kol != "sharpness" else "upper right")
ax[1].set_xlabel(f"variance of Laplacian\n({(d.sharpness > 4000).sum()} citra di atas 4.000 digabung di ujung kanan)")
ax[1].xaxis.set_major_formatter(FuncFormatter(ribu))
ax[2].xaxis.set_major_formatter(FuncFormatter(lambda x, _: kom(x, 1)))
fig.suptitle("Distribusi indikator kualitas 40.000 citra RSNA", fontweight="bold")
fig.tight_layout(); fig.savefig("gambar_laporan/Gambar_4-2_distribusi_kualitas_citra_722.png", dpi=200); plt.close(fig)

# ---------- 2. penentuan ambang ----------
s = pd.read_csv("results/patient_eval/val_gate_sapuan.csv").dropna(subset=["selisih_bawah"]).reset_index(drop=True)
T = json.load(open("results/patient_eval/val_gate.json"))["ambang_kontras_baru"]
i = int((s.ambang - T).abs().idxmin()); r = s.loc[i]
assert round(T, 1) == CONTRAST_THRESHOLD and i == s.selisih_bawah.idxmax()
print(f"terpilih {T:.2f}: {r.selisih_bawah:+.4f} (IK {r.ci_bawah:+.4f} s.d. {r.ci_atas:+.4f}); n={r.n_bawah:.0f}, positif={r.pos_bawah:.0f}; "
      f"IK di atas nol: {(s.ci_bawah > 0).sum()} dari {len(s)} calon")
fig, (a, c) = plt.subplots(2, 1, figsize=(8.6, 6.4), sharex=True, height_ratios=(3, 1.15))
a.axhline(0, color=ABU, lw=1)
for j, q in s.iterrows():
    w = MERAH if j == i else BIRU
    a.plot([q.ambang] * 2, [q.ci_bawah, q.ci_atas], color=w, lw=2, solid_capstyle="round")
    a.plot(q.ambang, q.selisih_bawah, "o", ms=8, color=w, mec="white", mew=1)
a.annotate(f"ambang terpilih {kom(T, 1)}\nselisih +{kom(r.selisih_bawah, 4)}\nIK 95% {kom(r.ci_bawah, 4)} s.d. +{kom(r.ci_atas, 4)}",
           (T, r.ci_atas), xytext=(64.6, .0112), fontsize=9.5, va="center", ha="left")
a.set_ylim(-.0075, .0132); a.set_yticks([-.005, 0, .005, .01]); a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: kom(x, 3)))
a.set_ylabel("AUC Model B − AUC Model A\n(irisan di bawah ambang)")
a.set_title("Penentuan ambang kontras pada 1.318 pasien validasi", fontweight="bold", loc="left")
c.bar(s.ambang, s.pos_bawah, width=.65, color=[MERAH if j == i else BIRU for j in s.index])
for j in (0, 1, i, len(s) - 1):
    c.text(s.ambang[j], s.pos_bawah[j] + 15, f"{s.pos_bawah[j]:.0f}", ha="center", fontsize=9)
c.set(ylabel="irisan positif\ndi bawah ambang", xlabel="calon ambang kontras (standar deviasi intensitas)", ylim=(0, 820))
fig.align_ylabels()
fig.text(.01, .005, "Titik = selisih AUC; garis = IK 95% (bootstrap per pasien, 1.000 ulangan). Semua IK mencakup nol: tidak ada calon yang signifikan.\n"
         "Calon pertama (39,7) tidak ditampilkan karena tidak ada irisan positif di bawahnya. Merah = ambang yang dipakai sistem.", fontsize=8.5, color=ABU)
fig.tight_layout(rect=(0, .055, 1, 1)); fig.savefig("gambar_laporan/Gambar_4-4_penentuan_ambang_722.png", dpi=200)
