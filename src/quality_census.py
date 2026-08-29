r"""
quality_census.py - Sensus kualitas citra untuk Tabel "Hasil Penilaian Kualitas Citra".

Menjalankan quality assessment (Stage 1) pada SELURUH citra sebuah dataset,
lalu mengelompokkan tiap citra ke dalam kategori:

    kualitas baik      - tidak ada indikator yang di bawah/atas ambang
    kontras rendah     - HANYA kontras (std dev) di bawah ambang
    blur berat         - HANYA ketajaman (var of Laplacian) di bawah ambang
    noise berlebih     - HANYA estimasi sigma noise di atas ambang
    kombinasi gangguan - dua atau lebih indikator bermasalah

Tiga indikator:
  1. kontras   = standar deviasi intensitas          (Gonzalez & Woods)
  2. ketajaman = variance of Laplacian               (Pech-Pacheco et al., 2000)
  3. noise     = estimasi sigma cepat                (Immerkaer, 1996)

AMBANG:
  Default memakai ambang terkalibrasi di quality_gate.py (persentil ke-10 dari
  604 citra CT klinis RS lokal): blur < 255, kontras < 81.
  Ambang noise TIDAK ada di quality_gate.py, jadi dikalibrasi dari data:
  persentil ke-90 distribusi sigma pada dataset yang sedang disensus
  (10% citra paling ber-noise). Bisa dikunci manual lewat --noise_thresh.

Keluaran (results/quality_census/<tag>/):
  <tag>_per_image.csv   - metrik & kategori tiap citra
  <tag>_census.json     - rekap: jumlah + persentase per kategori,
                          termasuk pecahan per kelas (perdarahan / non)
  <tag>_distribution.png- histogram tiga indikator + garis ambang

Contoh:
  py src/quality_census.py --csv data/processed_384/metadata.csv ^
      --img_dir data/processed_384/images --split all --tag rsna_40k

  py src/quality_census.py --csv "F:/CT SCAN ONLY/DATASET_RS/labels.csv" ^
      --img_dir "F:/CT SCAN ONLY/DATASET_RS/images" --split all --tag rs_local
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from quality_gate import (BLUR_THRESHOLD, CONTRAST_THRESHOLD, NOISE_THRESHOLD,
                          estimate_noise_sigma)

CATEGORIES = [
    "kualitas baik",
    "kontras rendah",
    "blur berat",
    "noise berlebih",
    "kombinasi gangguan",
]


def measure(path):
    """Ukur tiga indikator kualitas untuk satu file citra."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return {
        "contrast": float(img.std()),
        "sharpness": float(cv2.Laplacian(img, cv2.CV_64F).var()),
        "noise": estimate_noise_sigma(img),
    }


def _measure_item(args):
    """Pembungkus untuk pekerja proses paralel: (path, filename, label)."""
    path, filename, label = args
    m = measure(path)
    if m is None:
        return None
    m["filename"] = filename
    m["label"] = label
    return m


def categorize(row, blur_t, contrast_t, noise_t):
    """Petakan indikator ke salah satu dari lima kategori laporan."""
    flags = []
    if row["contrast"] < contrast_t:
        flags.append("kontras rendah")
    if row["sharpness"] < blur_t:
        flags.append("blur berat")
    if row["noise"] > noise_t:
        flags.append("noise berlebih")

    if not flags:
        return "kualitas baik"
    if len(flags) == 1:
        return flags[0]
    return "kombinasi gangguan"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None,
                    help="CSV berisi kolom 'filename'. Tidak dipakai bila --scan_dir.")
    ap.add_argument("--img_dir", default=None)
    ap.add_argument("--scan_dir", default=None,
                    help="Pindai seluruh citra di dalam pohon folder ini "
                         "(untuk koleksi mentah tanpa CSV label). "
                         "IDENTITAS DI NAMA FOLDER TIDAK DISIMPAN - berkas "
                         "hasil hanya memuat ID anonim.")
    ap.add_argument("--scan_ext", default=".jpg,.jpeg,.png,.bmp,.tif,.tiff")
    ap.add_argument("--split", default="all",
                    help="'all' = pakai semua baris; atau train/val/test.")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/quality_census")
    ap.add_argument("--blur_thresh", type=float, default=BLUR_THRESHOLD)
    ap.add_argument("--contrast_thresh", type=float, default=CONTRAST_THRESHOLD)
    ap.add_argument("--noise_thresh", type=float, default=None,
                    help=f"Kalau kosong: dikalibrasi ke persentil --noise_pct "
                         f"dataset ini. Ambang produksi saat ini: {NOISE_THRESHOLD}.")
    ap.add_argument("--noise_pct", type=float, default=90.0)
    ap.add_argument("--sample", type=int, default=0,
                    help="0 = semua citra. >0 = ambil sampel acak sebanyak N.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0,
                    help="Proses paralel; 0 = sebanyak inti CPU, 1 = tanpa paralel.")
    args = ap.parse_args()

    if args.scan_dir:
        # ---- mode pindai folder mentah (tanpa CSV label) ----
        # PENTING: nama folder pada koleksi rumah sakit dapat memuat identitas
        # pasien. Jalur asli HANYA dipakai untuk membaca berkas dan TIDAK
        # pernah ditulis ke berkas hasil; yang disimpan adalah ID anonim.
        root = Path(args.scan_dir)
        if not root.exists():
            raise SystemExit(f"Folder tidak ditemukan: {root}")
        ext = {e.strip().lower() for e in args.scan_ext.split(",") if e.strip()}
        print(f"Memindai {root} ...")
        berkas = [p for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in ext]
        print(f"  ditemukan {len(berkas):,} citra")
        if args.sample and args.sample < len(berkas):
            rng = np.random.default_rng(args.seed)
            idx = rng.choice(len(berkas), size=args.sample, replace=False)
            berkas = [berkas[i] for i in sorted(idx)]
            print(f"  diambil sampel acak {len(berkas):,} citra")

        # ID anonim per pasien berdasarkan folder induk, tanpa menyimpan namanya
        urut, tugas = {}, []
        for i, p in enumerate(berkas):
            induk = str(p.parent)
            if induk not in urut:
                urut[induk] = f"pasien_{len(urut) + 1:04d}"
            tugas.append((p, f"{urut[induk]}/img_{i + 1:06d}{p.suffix.lower()}", -1))
        print(f"  berasal dari {len(urut):,} folder (dianonimkan)")
        sumber = str(root)
    else:
        if not args.csv or not args.img_dir:
            raise SystemExit("Butuh --csv dan --img_dir, atau --scan_dir.")
        df = pd.read_csv(args.csv).copy()
        if args.split != "all":
            if "split" not in df.columns:
                raise ValueError(f"{args.csv} tidak punya kolom 'split'. "
                                 f"Pakai --split all.")
            df = df[df["split"] == args.split].reset_index(drop=True)
        if args.sample and args.sample < len(df):
            df = df.sample(n=args.sample, random_state=args.seed).reset_index(drop=True)
        img_dir = Path(args.img_dir)
        print(f"Sensus kualitas: {len(df):,} citra dari {args.csv} "
              f"(split={args.split})")
        tugas = [(img_dir / r.filename, r.filename, int(getattr(r, "label", -1)))
                 for r in df.itertuples()]
        sumber = args.csv

    rows = []
    if args.workers == 1:
        for t in tqdm(tugas, total=len(tugas), desc="Mengukur"):
            m = _measure_item(t)
            if m is not None:
                rows.append(m)
    else:
        # Pembacaan 40.000 PNG terbatas I/O + dekode; diparalelkan agar sensus
        # tidak memakan belasan menit setiap kali ambang dikalibrasi ulang.
        n_workers = args.workers if args.workers > 0 else (os.cpu_count() or 4)
        print(f"  Memakai {n_workers} proses paralel...")
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for m in tqdm(ex.map(_measure_item, tugas, chunksize=64),
                          total=len(tugas), desc="Mengukur"):
                if m is not None:
                    rows.append(m)

    per_img = pd.DataFrame(rows)
    if per_img.empty:
        raise SystemExit("Tidak ada citra yang berhasil dibaca.")

    # --- ambang noise: kalibrasi dari data kalau tidak dikunci manual ---
    if args.noise_thresh is None:
        noise_t = float(np.percentile(per_img["noise"], args.noise_pct))
        noise_src = f"persentil ke-{args.noise_pct:g} dataset ini"
    else:
        noise_t = float(args.noise_thresh)
        noise_src = "ditetapkan manual"

    per_img["kategori"] = per_img.apply(
        categorize, axis=1,
        blur_t=args.blur_thresh, contrast_t=args.contrast_thresh, noise_t=noise_t)

    # --- rekap keseluruhan ---
    n = len(per_img)
    counts = per_img["kategori"].value_counts().reindex(CATEGORIES, fill_value=0)
    overall = {c: {"jumlah": int(counts[c]),
                   "persentase": round(100.0 * counts[c] / n, 2)} for c in CATEGORIES}

    # --- rekap per kelas (perdarahan = 1, non-perdarahan = 0) ---
    per_class = {}
    for lab, name in [(1, "perdarahan"), (0, "non_perdarahan")]:
        sub = per_img[per_img["label"] == lab]
        if len(sub) == 0:
            continue
        c = sub["kategori"].value_counts().reindex(CATEGORIES, fill_value=0)
        per_class[name] = {
            "total": int(len(sub)),
            "kategori": {k: {"jumlah": int(c[k]),
                             "persentase": round(100.0 * c[k] / len(sub), 2)}
                         for k in CATEGORIES},
            # ringkasan 2 baris untuk Tabel 10 laporan
            "layak_kontrol": int(c["kualitas baik"]),
            "perlu_enhancement": int(len(sub) - c["kualitas baik"]),
        }

    payload = {
        "tag": args.tag,
        "sumber": sumber,
        "img_dir": args.img_dir,
        "split": args.split if not args.scan_dir else "seluruh folder",
        "n_images": n,
        "thresholds": {
            "blur_var_laplacian": args.blur_thresh,
            "contrast_std": args.contrast_thresh,
            "noise_sigma": round(noise_t, 4),
            "noise_threshold_source": noise_src,
        },
        "statistik": {
            k: {"mean": round(float(per_img[k].mean()), 3),
                "std": round(float(per_img[k].std()), 3),
                "min": round(float(per_img[k].min()), 3),
                "p10": round(float(np.percentile(per_img[k], 10)), 3),
                "median": round(float(per_img[k].median()), 3),
                "p90": round(float(np.percentile(per_img[k], 90)), 3),
                "max": round(float(per_img[k].max()), 3)}
            for k in ["contrast", "sharpness", "noise"]
        },
        "kategori_keseluruhan": overall,
        "kategori_per_kelas": per_class,
    }

    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    per_img.to_csv(out_dir / f"{args.tag}_per_image.csv", index=False)
    (out_dir / f"{args.tag}_census.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- histogram tiga indikator ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    specs = [("contrast", "Kontras (std dev)", args.contrast_thresh, "di bawah = kontras rendah"),
             ("sharpness", "Ketajaman (var of Laplacian)", args.blur_thresh, "di bawah = blur"),
             ("noise", "Noise (sigma, Immerkaer)", noise_t, "di atas = noise berlebih")]
    for ax, (key, title, thr, note) in zip(axes, specs):
        ax.hist(per_img[key], bins=60, color="steelblue", alpha=0.8)
        ax.axvline(thr, color="red", ls="--", lw=1.8, label=f"ambang = {thr:.1f}\n({note})")
        ax.set_title(title)
        ax.set_xlabel("nilai")
        ax.set_ylabel("jumlah citra")
        ax.legend(fontsize=8)
    fig.suptitle(f"Distribusi indikator kualitas citra [{args.tag}] (n={n:,})",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / f"{args.tag}_distribution.png", dpi=140)
    plt.close(fig)

    # --- cetak ringkas ---
    print("\n" + "=" * 68)
    print(f"  SENSUS KUALITAS CITRA  [{args.tag}]   n = {n:,}")
    print("=" * 68)
    print(f"  Ambang: kontras < {args.contrast_thresh}  |  ketajaman < {args.blur_thresh}"
          f"  |  noise > {noise_t:.2f} ({noise_src})")
    print("-" * 68)
    print(f"  {'kategori':<24}{'jumlah':>10}{'persentase':>14}")
    for c in CATEGORIES:
        print(f"  {c:<24}{overall[c]['jumlah']:>10,}{overall[c]['persentase']:>13.2f}%")
    print(f"  {'TOTAL':<24}{n:>10,}{100.0:>13.2f}%")
    if per_class:
        print("-" * 68)
        print(f"  {'kelas':<18}{'layak (kontrol)':>18}{'perlu enhancement':>20}")
        for name, d in per_class.items():
            print(f"  {name:<18}{d['layak_kontrol']:>18,}{d['perlu_enhancement']:>20,}")
    print("=" * 68)
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
