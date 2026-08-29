r"""
calibrate_noise.py - Memilih & mengkalibrasi estimator noise untuk quality gate.

MASALAH YANG DIPECAHKAN
  Estimator Immerkaer (1996) menghitung rata-rata respons kernel Laplacian
  ganda. Rata-rata itu ikut membesar oleh DETAIL ANATOMI berfrekuensi tinggi,
  bukan hanya oleh derau. Akibatnya citra CT yang paling TAJAM justru dinilai
  paling ber-noise - persis kebalikan dari yang diinginkan quality gate.

  Estimator MAD-wavelet (Donoho & Johnstone, 1994) memakai MEDIAN absolute
  deviation pada subband diagonal (HH). Median bersifat robust terhadap
  pencilan, sehingga tepi dan detail tajam tidak mendominasi estimasi.

CARA MEMILIH (empiris, bukan asumsi)
  Ambil citra CT berkualitas baik, lalu tambahkan Gaussian noise dengan sigma
  yang DIKETAHUI (0, 5, 10, 15). Estimator yang baik harus:
    (a) memberi nilai RENDAH pada citra bersih walau citra itu sangat tajam,
    (b) naik mengikuti sigma sebenarnya,
    (c) memisahkan citra bersih dari citra ber-noise tanpa tumpang tindih.
  Metrik pemisahan yang dipakai: AUC "bersih vs ber-noise" dan rasio antara
  persentil ke-99 citra bersih terhadap persentil ke-1 citra ber-noise.

AMBANG
  Ditetapkan pada persentil ke-99 distribusi citra BERSIH, yaitu nilai yang
  praktis tidak pernah dilampaui citra berkualitas baik. Dengan begitu
  quality gate tidak salah menandai citra bagus (skenario yang sebelumnya
  gagal pada pengujian black-box).

Keluaran (results/noise_calib/<tag>/):
  <tag>_noise_calib.json  - statistik, AUC pemisahan, ambang usulan
  <tag>_noise_calib.png   - distribusi tiap estimator per tingkat noise

Contoh:
  py src/calibrate_noise.py --csv data/processed_384/metadata.csv ^
      --img_dir data/processed_384/images --split test --sample 300 --tag rsna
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

from quality_gate import (REFERENCE_BLUR_MIN, REFERENCE_CONTRAST_MIN,
                          estimate_noise_sigma_immerkaer as sigma_immerkaer,
                          estimate_noise_sigma as sigma_mad_produksi)

#: sigma noise sintetis yang diuji (0 = citra bersih)
SIGMA_UJI = [0.0, 5.0, 10.0, 15.0]


#: kedua estimator yang dibandingkan; mad_wavelet adalah yang dipakai produksi
ESTIMATOR = {"immerkaer": sigma_immerkaer, "mad_wavelet": sigma_mad_produksi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--sample", type=int, default=300,
                    help="Jumlah citra berkualitas baik yang dipakai.")
    ap.add_argument("--pool", type=int, default=6000)
    ap.add_argument("--blur_thresh", type=float, default=REFERENCE_BLUR_MIN,
                    help="Syarat KETAJAMAN citra bersih (bukan ambang gate).")
    ap.add_argument("--contrast_thresh", type=float, default=REFERENCE_CONTRAST_MIN,
                    help="Syarat KONTRAS citra bersih (bukan ambang gate).")
    ap.add_argument("--persentil_ambang", type=float, default=99.0,
                    help="Ambang diambil dari persentil ini pada citra bersih.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/noise_calib")
    args = ap.parse_args()

    df = pd.read_csv(args.csv).copy()
    if args.split != "all" and "split" in df.columns:
        df = df[df["split"] == args.split]
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True).head(args.pool)

    img_dir = Path(args.img_dir)
    imgs = []
    print("Mengumpulkan citra berkualitas baik (lolos ambang kontras & ketajaman)...")
    for r in tqdm(df.itertuples(), total=len(df), desc="Menyaring"):
        im = cv2.imread(str(img_dir / r.filename), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        if (im.std() >= args.contrast_thresh
                and cv2.Laplacian(im, cv2.CV_64F).var() >= args.blur_thresh):
            imgs.append(im)
        if len(imgs) >= args.sample:
            break
    if not imgs:
        raise SystemExit("Tidak ada citra berkualitas baik yang ditemukan.")
    print(f"  -> {len(imgs)} citra bersih berkualitas baik")

    rng = np.random.default_rng(args.seed)
    rows = []
    for i, im in enumerate(tqdm(imgs, desc="Mengukur")):
        tajam = float(cv2.Laplacian(im, cv2.CV_64F).var())
        for s in SIGMA_UJI:
            x = im if s == 0 else np.clip(
                im.astype(np.float32) + rng.normal(0, s, im.shape), 0, 255
            ).astype(np.uint8)
            rec = {"idx": i, "sigma_asli": s, "ketajaman": tajam}
            for nama, fn in ESTIMATOR.items():
                rec[nama] = fn(x)
            rows.append(rec)
    d = pd.DataFrame(rows)

    bersih = d[d.sigma_asli == 0]
    bernoise = d[d.sigma_asli > 0]

    sigma_terkecil = min(s for s in SIGMA_UJI if s > 0)
    hasil = {}
    for nama in ESTIMATOR:
        y = (d.sigma_asli > 0).astype(int).values
        auc = float(roc_auc_score(y, d[nama].values))
        p99 = float(np.percentile(bersih[nama], args.persentil_ambang))
        maks_bersih = float(bersih[nama].max())
        min_noise = float(d[d.sigma_asli == sigma_terkecil][nama].min())
        # korelasi dengan ketajaman pada citra BERSIH: makin kecil makin baik,
        # karena artinya estimator tidak mengira detail sebagai derau.
        # NaN kalau nilainya konstan (estimator sama sekali tak terpengaruh detail).
        with np.errstate(invalid="ignore", divide="ignore"):
            kor = np.corrcoef(bersih["ketajaman"], bersih[nama])[0, 1]
        korelasi = 0.0 if not np.isfinite(kor) else float(kor)

        # AMBANG MAX-MARGIN: kalau distribusi citra bersih dan citra ber-noise
        # paling ringan benar-benar terpisah, ambang ditaruh di TENGAH celah
        # kosong - bukan menempel di tepi salah satunya. Kalau tumpang tindih,
        # jatuh kembali ke persentil citra bersih.
        terpisah = maks_bersih < min_noise
        if terpisah:
            ambang = (maks_bersih + min_noise) / 2.0
            dasar = (f"titik tengah celah kosong antara nilai maksimum citra "
                     f"bersih ({maks_bersih:.4f}) dan nilai minimum citra "
                     f"ber-noise sigma {sigma_terkecil:g} ({min_noise:.4f})")
        else:
            ambang = p99
            dasar = (f"persentil ke-{args.persentil_ambang:g} citra bersih "
                     f"(distribusi tumpang tindih, tidak ada celah kosong)")

        hasil[nama] = {
            "auc_bersih_vs_bernoise": auc,
            "korelasi_dengan_ketajaman_pada_citra_bersih": korelasi,
            "citra_bersih": {
                "mean": float(bersih[nama].mean()),
                "median": float(bersih[nama].median()),
                "p99": p99, "max": maks_bersih},
            f"min_pada_sigma_{sigma_terkecil:g}": min_noise,
            "per_sigma": {str(s): float(d[d.sigma_asli == s][nama].mean())
                          for s in SIGMA_UJI},
            "ambang_usulan": round(ambang, 4),
            "dasar_ambang": dasar,
            "margin_bawah": round(ambang - maks_bersih, 4),
            "margin_atas": round(min_noise - ambang, 4),
            "terpisah_sempurna": bool(terpisah),
        }

    terbaik = max(hasil, key=lambda k: (hasil[k]["terpisah_sempurna"],
                                        hasil[k]["auc_bersih_vs_bernoise"],
                                        -abs(hasil[k]["korelasi_dengan_ketajaman_pada_citra_bersih"])))

    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    d.to_csv(out_dir / f"{args.tag}_noise_raw.csv", index=False)
    payload = {"tag": args.tag, "csv": args.csv, "split": args.split,
               "n_citra_bersih": len(imgs), "sigma_diuji": SIGMA_UJI,
               "persentil_ambang": args.persentil_ambang,
               "estimator": hasil, "estimator_terpilih": terbaik,
               "ambang_terpilih": hasil[terbaik]["ambang_usulan"]}
    (out_dir / f"{args.tag}_noise_calib.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fig, axes = plt.subplots(1, len(ESTIMATOR), figsize=(6.5 * len(ESTIMATOR), 4.4))
    for ax, nama in zip(np.atleast_1d(axes), ESTIMATOR):
        for s in SIGMA_UJI:
            ax.hist(d[d.sigma_asli == s][nama], bins=40, alpha=0.55,
                    label=f"sigma asli = {s:g}")
        ax.axvline(hasil[nama]["ambang_usulan"], color="red", ls="--", lw=1.8,
                   label=f"ambang p{args.persentil_ambang:g} = "
                         f"{hasil[nama]['ambang_usulan']:.3f}")
        ax.set_title(f"{nama}  (AUC {hasil[nama]['auc_bersih_vs_bernoise']:.4f}, "
                     f"korelasi ketajaman "
                     f"{hasil[nama]['korelasi_dengan_ketajaman_pada_citra_bersih']:+.2f})",
                     fontsize=10)
        ax.set_xlabel("estimasi sigma")
        ax.set_ylabel("jumlah citra")
        ax.legend(fontsize=8)
    fig.suptitle(f"Kalibrasi estimator noise [{args.tag}] - n={len(imgs)} citra bersih",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / f"{args.tag}_noise_calib.png", dpi=140)
    plt.close(fig)

    print("\n" + "=" * 96)
    print(f"  KALIBRASI ESTIMATOR NOISE  [{args.tag}]   n = {len(imgs)} citra bersih")
    print("=" * 96)
    print(f"  {'Estimator':<16}{'AUC':>8}{'kor. ketajaman':>17}"
          f"{'p99 bersih':>13}{'ambang':>10}{'terpisah':>11}")
    print("-" * 96)
    for nama, h in hasil.items():
        print(f"  {nama:<16}{h['auc_bersih_vs_bernoise']:>8.4f}"
              f"{h['korelasi_dengan_ketajaman_pada_citra_bersih']:>+17.3f}"
              f"{h['citra_bersih']['p99']:>13.4f}{h['ambang_usulan']:>10.4f}"
              f"{('ya' if h['terpisah_sempurna'] else 'tidak'):>11}")
    print("-" * 96)
    print("  Rata-rata estimasi per tingkat noise sebenarnya:")
    print(f"  {'sigma asli':<14}" + "".join(f"{n:>18}" for n in ESTIMATOR))
    for s in SIGMA_UJI:
        print(f"  {s:<14g}" + "".join(f"{hasil[n]['per_sigma'][str(s)]:>18.4f}"
                                      for n in ESTIMATOR))
    print("-" * 96)
    print(f"  TERPILIH: {terbaik}  ->  NOISE_THRESHOLD = "
          f"{hasil[terbaik]['ambang_usulan']:.4f}")
    print("=" * 96)
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
