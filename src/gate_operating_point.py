r"""
gate_operating_point.py - Menentukan ambang quality gate dari BUKTI, bukan
dari persentil sebuah populasi.

MASALAH DENGAN AMBANG PERSENTIL
  Ambang kontras 81 diturunkan dari persentil ke-10 sebuah subset kecil.
  Nilai seperti standar deviasi intensitas dan variance of Laplacian sangat
  bergantung pada akuisisi, rekonstruksi, windowing, resolusi, dan seberapa
  besar latar hitam ikut terhitung. Akibatnya ambang yang menandai 21% citra
  pada satu koleksi dapat menandai 85% pada koleksi lain, sehingga gate
  kehilangan sifat selektifnya.

GAGASAN DI SINI
  Gate seharusnya menyalakan CLAHE hanya pada citra yang MEMANG diuntungkan
  oleh CLAHE. Pertanyaannya menjadi empiris: pada tingkat kontras berapa
  Model B (dilatih dengan CLAHE) mulai mengungguli Model A (tanpa CLAHE)?

  Pertanyaan itu dapat dijawab tanpa degradasi buatan, karena probabilitas
  kedua model pada data uji NYATA sudah tersimpan. Citra uji dikelompokkan
  menurut kontras aslinya, lalu pada tiap kelompok dibandingkan AUC Model A
  dan Model B. Titik potong tempat Model B mulai unggul adalah ambang gate
  yang berbasis bukti.

Masukan:
  --probs_a / --probs_b : .npz keluaran eval_ablation.py (Model A dan Model B)
  --csv / --img_dir     : dataset uji yang sama dengan probabilitas tersebut
  --quality_csv         : (opsional) hasil quality_census agar kontras tidak
                          perlu dihitung ulang

Keluaran (results/gate_point/<tag>/):
  <tag>_bins.csv        - AUC per kelompok kontras
  <tag>_gate.json       - ambang usulan + alasannya
  <tag>_gate.png        - grafik selisih AUC terhadap kontras

Contoh:
  py src/gate_operating_point.py ^
      --probs_a results/ablation/A_rsna_probs.npz ^
      --probs_b results/ablation/B_rsna_probs.npz ^
      --csv data/processed_384/metadata.csv --split test ^
      --quality_csv results/quality_census/rsna_40k/rsna_40k_per_image.csv ^
      --tag rsna
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm import tqdm


def auc_aman(y, p):
    """AUC; None kalau satu kelas saja."""
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def bootstrap_selisih(y, pa, pb, n_boot, rng):
    """IK 95% selisih AUC (B - A) pada kelompok yang sama."""
    ipos, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(ipos) < 3 or len(ineg) < 3:
        return None, None, None
    d = []
    for _ in range(n_boot):
        bi = np.concatenate([rng.choice(ipos, len(ipos), replace=True),
                             rng.choice(ineg, len(ineg), replace=True)])
        yb = y[bi]
        if len(np.unique(yb)) < 2:
            continue
        d.append(roc_auc_score(yb, pb[bi]) - roc_auc_score(yb, pa[bi]))
    if not d:
        return None, None, None
    d = np.asarray(d)
    p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
    return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)),
            float(min(1.0, p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs_a", required=True)
    ap.add_argument("--probs_b", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img_dir", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--quality_csv", default=None,
                    help="CSV hasil quality_census agar kontras tidak dihitung ulang.")
    ap.add_argument("--n_bins", type=int, default=6)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/gate_point")
    args = ap.parse_args()

    da = np.load(args.probs_a)
    db = np.load(args.probs_b)
    y, pa, pb = np.asarray(da["y"]).ravel(), np.asarray(da["p"]).ravel(), np.asarray(db["p"]).ravel()
    if not np.array_equal(y, np.asarray(db["y"]).ravel()):
        raise SystemExit("Label pada kedua berkas probabilitas tidak sama.")

    df = pd.read_csv(args.csv)
    if args.split != "all" and "split" in df.columns:
        df = df[df["split"] == args.split].reset_index(drop=True)
    if len(df) != len(y):
        raise SystemExit(f"Jumlah baris tidak cocok: {len(df)} vs {len(y)}.")

    # ---- kontras tiap citra ----
    if args.quality_csv and Path(args.quality_csv).exists():
        q = pd.read_csv(args.quality_csv).set_index("filename")
        kontras = q.loc[df["filename"], "contrast"].to_numpy()
        print(f"Kontras diambil dari {args.quality_csv}")
    else:
        if not args.img_dir:
            raise SystemExit("Butuh --img_dir atau --quality_csv.")
        kontras = []
        for fn in tqdm(df["filename"], desc="Mengukur kontras"):
            im = cv2.imread(str(Path(args.img_dir) / fn), cv2.IMREAD_GRAYSCALE)
            kontras.append(float(im.std()) if im is not None else np.nan)
        kontras = np.asarray(kontras)

    ok = np.isfinite(kontras)
    y, pa, pb, kontras = y[ok], pa[ok], pb[ok], kontras[ok]
    print(f"n = {len(y):,} citra uji ({int(y.sum())} ICH / {int((y==0).sum())} non)")

    # ---- bagi menjadi kelompok kontras berukuran sama ----
    tepi = np.quantile(kontras, np.linspace(0, 1, args.n_bins + 1))
    tepi[0], tepi[-1] = kontras.min() - 1e-6, kontras.max() + 1e-6
    rng = np.random.default_rng(args.seed)

    baris = []
    for i in range(args.n_bins):
        m = (kontras >= tepi[i]) & (kontras < tepi[i + 1])
        if m.sum() < 20:
            continue
        aa, ab = auc_aman(y[m], pa[m]), auc_aman(y[m], pb[m])
        if aa is None or ab is None:
            continue
        lo, hi, p = bootstrap_selisih(y[m], pa[m], pb[m], args.n_boot, rng)
        baris.append({
            "bin": i + 1,
            "kontras_min": float(tepi[i]), "kontras_maks": float(tepi[i + 1]),
            "kontras_tengah": float(np.median(kontras[m])),
            "n": int(m.sum()), "n_ich": int(y[m].sum()),
            "auc_model_a": aa, "auc_model_b": ab, "selisih_b_minus_a": ab - aa,
            "ci95_bawah": lo, "ci95_atas": hi, "p": p,
            "b_lebih_baik": bool(ab > aa),
        })
    tab = pd.DataFrame(baris)
    if tab.empty:
        raise SystemExit("Tidak ada kelompok yang memenuhi syarat.")

    # ---- sapuan ambang: untuk tiap kandidat T, bandingkan A vs B pada citra
    #      yang AKAN di-CLAHE (kontras < T) dan pada sisanya (kontras >= T).
    #      Gate yang baik: Model B unggul di bawah T, Model A unggul di atas T.
    kandidat = np.quantile(kontras, np.linspace(0.05, 0.95, 19))
    sapu = []
    for T in kandidat:
        m = kontras < T
        if m.sum() < 150 or (~m).sum() < 150:
            continue
        a_in, b_in = auc_aman(y[m], pa[m]), auc_aman(y[m], pb[m])
        a_out, b_out = auc_aman(y[~m], pa[~m]), auc_aman(y[~m], pb[~m])
        if None in (a_in, b_in, a_out, b_out):
            continue
        lo, hi, p = bootstrap_selisih(y[m], pa[m], pb[m], args.n_boot, rng)
        sapu.append({
            "ambang": float(T), "n_di_bawah": int(m.sum()),
            "persen_ter_flag": float(100.0 * m.mean()),
            "auc_a_di_bawah": a_in, "auc_b_di_bawah": b_in,
            "selisih_di_bawah": b_in - a_in,
            "ci95_bawah": lo, "ci95_atas": hi, "p": p,
            "auc_a_di_atas": a_out, "auc_b_di_atas": b_out,
            "selisih_di_atas": b_out - a_out,
        })
    sweep = pd.DataFrame(sapu)

    # Ambang terpilih: yang memberi keuntungan Model B terbesar pada citra yang
    # di-CLAHE, DAN keuntungan itu tidak sekadar derau (batas bawah IK > 0).
    batas, dasar = None, ""
    if len(sweep):
        sah = sweep[(sweep["selisih_di_bawah"] > 0) & (sweep["ci95_bawah"] > 0)]
        if len(sah):
            r = sah.loc[sah["selisih_di_bawah"].idxmax()]
            batas = float(r["ambang"])
            dasar = (f"ambang dengan keuntungan Model B terbesar yang batas "
                     f"bawah IK 95%-nya masih di atas nol "
                     f"({r['selisih_di_bawah']:+.4f})")
        else:
            r = sweep.loc[sweep["selisih_di_bawah"].idxmax()]
            batas = float(r["ambang"])
            dasar = ("TIDAK ADA ambang yang keuntungannya signifikan secara "
                     "statistik pada citra uji nyata; nilai berikut hanya "
                     "keuntungan numerik terbesar dan belum dapat dijadikan "
                     "dasar yang kuat")
    else:
        batas = float(kontras.min())
        dasar = "sapuan ambang tidak menghasilkan kandidat yang memenuhi syarat"

    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out_dir / f"{args.tag}_bins.csv", index=False)
    if len(sweep):
        sweep.to_csv(out_dir / f"{args.tag}_sweep.csv", index=False)
    (out_dir / f"{args.tag}_gate.json").write_text(json.dumps({
        "tag": args.tag, "n": int(len(y)), "n_bins": args.n_bins,
        "ambang_kontras_usulan": round(batas, 2), "dasar": dasar,
        "bins": json.loads(tab.round(6).to_json(orient="records")),
        "sapuan_ambang": json.loads(sweep.round(6).to_json(orient="records"))
                          if len(sweep) else [],
        "catatan": ("Ambang ditentukan dari perbandingan Model A dan Model B "
                    "pada citra uji NYATA yang dikelompokkan menurut kontras "
                    "aslinya, bukan dari persentil distribusi populasi."),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.axhline(0, color="gray", lw=1)
    warna = ["#2a9d8f" if s > 0 else "#e76f51" for s in tab["selisih_b_minus_a"]]
    ax.bar(range(len(tab)), tab["selisih_b_minus_a"], color=warna)
    for i, r in enumerate(tab.itertuples()):
        if r.ci95_bawah is not None:
            ax.plot([i, i], [r.ci95_bawah, r.ci95_atas], color="black", lw=1.2)
    ax.set_xticks(range(len(tab)))
    ax.set_xticklabels([f"{r.kontras_min:.0f}-{r.kontras_maks:.0f}\nn={r.n}"
                        for r in tab.itertuples()], fontsize=8)
    ax.set_xlabel("Kelompok kontras citra (standar deviasi intensitas)")
    ax.set_ylabel("AUC Model B  −  AUC Model A")
    ax.set_title("Pada kontras berapa CLAHE mulai membantu?\n"
                 "(hijau = Model B unggul, merah = Model A unggul)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / f"{args.tag}_gate.png", dpi=150)
    plt.close(fig)

    print("\n" + "=" * 100)
    print(f"  AUC MODEL A vs MODEL B MENURUT KONTRAS CITRA  [{args.tag}]")
    print("=" * 100)
    print(f"  {'Rentang kontras':<20}{'n':>7}{'ICH':>6}{'AUC A':>9}{'AUC B':>9}"
          f"{'B - A':>10}{'IK 95%':>22}{'p':>8}")
    print("-" * 100)
    for r in tab.itertuples():
        ci = (f"[{r.ci95_bawah:+.4f}; {r.ci95_atas:+.4f}]"
              if r.ci95_bawah is not None else "-")
        pp = f"{r.p:.3f}" if r.p is not None else "-"
        print(f"  {f'{r.kontras_min:.1f} - {r.kontras_maks:.1f}':<20}{r.n:>7,}"
              f"{r.n_ich:>6}{r.auc_model_a:>9.4f}{r.auc_model_b:>9.4f}"
              f"{r.selisih_b_minus_a:>+10.4f}{ci:>22}{pp:>8}")
    if len(sweep):
        print("\n" + "=" * 100)
        print("  SAPUAN AMBANG: kalau gate menyala pada kontras < T,")
        print("  apakah Model B unggul pada citra yang di-CLAHE?")
        print("=" * 100)
        print(f"  {'T':>7}{'% ter-flag':>12}{'AUC A':>9}{'AUC B':>9}"
              f"{'B-A (di bawah T)':>19}{'IK 95%':>22}{'p':>8}"
              f"{'B-A (di atas T)':>18}")
        print("-" * 100)
        for r in sweep.itertuples():
            ci = (f"[{r.ci95_bawah:+.4f}; {r.ci95_atas:+.4f}]"
                  if r.ci95_bawah is not None else "-")
            pp = f"{r.p:.3f}" if r.p is not None else "-"
            print(f"  {r.ambang:>7.1f}{r.persen_ter_flag:>11.1f}%"
                  f"{r.auc_a_di_bawah:>9.4f}{r.auc_b_di_bawah:>9.4f}"
                  f"{r.selisih_di_bawah:>+19.4f}{ci:>22}{pp:>8}"
                  f"{r.selisih_di_atas:>+18.4f}")
    print("=" * 100)
    print(f"  AMBANG USULAN: kontras < {batas:.1f}")
    print(f"  Dasar: {dasar}")
    print("=" * 100)
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
