r"""
clahe_final_eval.py - Evaluasi akhir CLAHE pada DATA UJI dengan parameter terpilih.

Menghasilkan data untuk tiga tabel Bab 4:
  (1) Perbandingan Kualitas Citra Berdasarkan Metode
      baris: Kontrol (A) / Tanpa enhancement (B) / Histogram Equalization / CLAHE
  (2) Perubahan Kualitas Sebelum dan Sesudah CLAHE
      baris: MSE, PSNR, SSIM, Entropy, CII, Ketajaman + perubahan absolut & persen
  (3) Hasil Berdasarkan Jenis Degradasi
      baris: penurunan kontras, Gaussian noise, Gaussian blur, motion blur, gabungan

Juga menyimpan metrik PER CITRA (berpasangan: sebelum vs sesudah pada citra yang
sama) yang dipakai clahe_stats.py untuk uji normalitas & uji beda.

Parameter CLAHE default = hasil clahe_param_sweep.py pada split validasi.
Jalankan sweep dulu, lalu masukkan hasilnya lewat --clip/--tile.

Keluaran (results/clahe_final/<tag>/):
  <tag>_per_image.csv     - metrik tiap citra x jenis degradasi x tingkat x metode
  <tag>_metode.csv        - Tabel (1)
  <tag>_perubahan.csv     - Tabel (2)
  <tag>_per_degradasi.csv - Tabel (3)
  <tag>_final.json        - semua angka di atas dalam satu berkas
  <tag>_contoh.png        - panel visual A / B / CLAHE untuk lampiran gambar

Contoh:
  py src/clahe_final_eval.py --csv data/processed_384/metadata.csv ^
      --img_dir data/processed_384/images --split test ^
      --clip 2.0 --tile 4 --sample 400 --tag rsna_test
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
from tqdm import tqdm

from degrade import (DEGRADATION_GRADES, DEGRADATION_TYPES, METRIC_KEYS,
                     METRIC_LABEL_ID, TYPE_LABEL_ID, apply_clahe, apply_he,
                     degrade, full_metrics)
from quality_gate import REFERENCE_BLUR_MIN, REFERENCE_CONTRAST_MIN

#: keterangan parameter tiap tingkat, untuk kolom "Parameter" pada tabel laporan
PARAM_LABEL = {
    ("contrast_local", "ringan"): "faktor kontras spasial 0,70-0,90 + kabut 6",
    ("contrast_local", "sedang"): "faktor kontras spasial 0,50-0,75 + kabut 14",
    ("contrast_local", "berat"):  "faktor kontras spasial 0,30-0,60 + kabut 22",
    ("contrast", "ringan"): "faktor kontras 0,8",
    ("contrast", "sedang"): "faktor kontras 0,6",
    ("contrast", "berat"):  "faktor kontras 0,4",
}

METODE_LABEL = {
    "kontrol": "Kontrol (citra referensi)",
    "tanpa_enhancement": "Tanpa enhancement",
    "he": "Histogram Equalization",
    "clahe": "CLAHE",
}


def is_good_reference(img, blur_t, contrast_t):
    return (float(img.std()) >= contrast_t
            and float(cv2.Laplacian(img, cv2.CV_64F).var()) >= blur_t)


def interpretasi(psnr_before, psnr_after, ssim_before, ssim_after):
    """Kalimat interpretasi otomatis untuk tabel per JENIS degradasi."""
    d_psnr = psnr_after - psnr_before
    d_ssim = ssim_after - ssim_before
    if d_psnr > 0 and d_ssim > 0:
        return "CLAHE efektif: PSNR dan SSIM sama-sama meningkat"
    if d_psnr > 0 or d_ssim > 0:
        return "Efektif sebagian: hanya salah satu metrik yang meningkat"
    return "Kurang efektif: CLAHE tidak memulihkan degradasi jenis ini"


def interpretasi_tingkat(psnr_before, psnr_after, ssim_before, ssim_after):
    """Kalimat interpretasi untuk tabel per TINGKAT keparahan degradasi."""
    d_psnr = psnr_after - psnr_before
    d_ssim = ssim_after - ssim_before
    if d_psnr > 0 and d_ssim > 0:
        return "CLAHE efektif: PSNR dan SSIM sama-sama meningkat"
    if d_psnr > 0 or d_ssim > 0:
        return "Efektif sebagian: hanya salah satu metrik yang meningkat"
    return ("Tidak efektif: citra sudah mendekati referensi sehingga CLAHE "
            "justru menurunkan kesetiaan terhadap citra acuan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--sample", type=int, default=400,
                    help="Jumlah citra referensi berkualitas baik yang dipakai.")
    ap.add_argument("--pool", type=int, default=6000)
    ap.add_argument("--clip", type=float, required=True,
                    help="Clip limit terpilih dari clahe_param_sweep.py.")
    ap.add_argument("--tile", type=int, required=True,
                    help="Tile grid size terpilih (mis. 4 untuk 4x4).")
    # Default HANYA penurunan kontras, sesuai Bab 3 laporan (Tabel "Jenis
    # Pendekatan Kualitas Citra") yang menetapkan penurunan kontras sebagai
    # satu-satunya degradasi terkontrol. Jenis lain (noise/blur/motion) tetap
    # tersedia lewat --types untuk keperluan uji tambahan, tetapi TIDAK
    # dijalankan secara default agar hasil tidak melampaui metode yang ditetapkan.
    ap.add_argument("--types", nargs="+", default=["contrast_local"],
                    help=f"Pilihan: {', '.join(DEGRADATION_TYPES)}")
    ap.add_argument("--grades", nargs="+", default=DEGRADATION_GRADES)
    ap.add_argument("--primary_type", default="contrast_local",
                    help="Jenis degradasi yang dipakai untuk Tabel (1) dan (2), "
                         "yaitu fokus utama CLAHE.")
    ap.add_argument("--blur_thresh", type=float, default=REFERENCE_BLUR_MIN,
                    help="Syarat KETAJAMAN citra referensi (bukan ambang gate).")
    ap.add_argument("--contrast_thresh", type=float, default=REFERENCE_CONTRAST_MIN,
                    help="Syarat KONTRAS citra referensi (bukan ambang gate).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/clahe_final")
    args = ap.parse_args()

    # ---------- kumpulkan citra referensi ----------
    df = pd.read_csv(args.csv).copy()
    if args.split != "all":
        if "split" not in df.columns:
            raise ValueError(f"{args.csv} tidak punya kolom 'split'. Pakai --split all.")
        df = df[df["split"] == args.split].reset_index(drop=True)
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    if args.pool:
        df = df.head(args.pool)

    img_dir = Path(args.img_dir)
    refs, ref_names, ref_labels = [], [], []
    target = args.sample if args.sample else len(df)
    print(f"Mencari citra referensi berkualitas baik pada split '{args.split}'...")
    for r in tqdm(df.itertuples(), total=len(df), desc="Menyaring"):
        img = cv2.imread(str(img_dir / r.filename), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if is_good_reference(img, args.blur_thresh, args.contrast_thresh):
            refs.append(img)
            ref_names.append(r.filename)
            ref_labels.append(int(getattr(r, "label", -1)))
        if len(refs) >= target:
            break
    if not refs:
        raise SystemExit("Tidak ada citra referensi yang lolos ambang kualitas.")
    print(f"  -> {len(refs)} citra referensi")

    print(f"Evaluasi: {len(args.types)} jenis degradasi x {len(args.grades)} tingkat "
          f"x 4 metode, CLAHE(clip={args.clip:g}, tile={args.tile}x{args.tile})")

    # ---------- hitung metrik per citra ----------
    rows = []
    for i, (ref, name, lab) in enumerate(
            tqdm(list(zip(refs, ref_names, ref_labels)), desc="Evaluasi")):
        m_ctrl = full_metrics(ref, ref, ref)
        for dtype in args.types:
            for grade in args.grades:
                deg = degrade(ref, dtype, grade, seed=args.seed + i)
                variants = {
                    "kontrol": ref,
                    "tanpa_enhancement": deg,
                    "he": apply_he(deg),
                    "clahe": apply_clahe(deg, args.clip, args.tile),
                }
                for metode, im in variants.items():
                    m = m_ctrl if metode == "kontrol" else full_metrics(im, ref, deg)
                    rows.append({"filename": name, "label": lab, "jenis": dtype,
                                 "tingkat": grade, "metode": metode, **m})

    pi = pd.DataFrame(rows)
    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    pi.to_csv(out_dir / f"{args.tag}_per_image.csv", index=False)

    cols = METRIC_KEYS + ["contrast"]

    # ---------- Tabel (1): perbandingan metode (pada jenis degradasi utama) ----------
    prim = pi[pi.jenis == args.primary_type]
    tab_metode = (prim.groupby("metode", as_index=False)[cols]
                  .mean()
                  .set_index("metode")
                  .reindex(["kontrol", "tanpa_enhancement", "he", "clahe"])
                  .reset_index())
    tab_metode.insert(1, "label", tab_metode["metode"].map(METODE_LABEL))
    tab_metode.to_csv(out_dir / f"{args.tag}_metode.csv", index=False)

    # ---------- Tabel (2): perubahan sebelum vs sesudah CLAHE ----------
    before = prim[prim.metode == "tanpa_enhancement"][cols].mean()
    after = prim[prim.metode == "clahe"][cols].mean()
    perubahan = []
    for k in METRIC_KEYS:
        b, a = float(before[k]), float(after[k])
        d = a - b
        pct = (d / b * 100.0) if abs(b) > 1e-12 else float("nan")
        perubahan.append({"metrik": METRIC_LABEL_ID[k], "key": k,
                          "sebelum": b, "sesudah": a,
                          "perubahan_absolut": d, "perubahan_persen": pct})
    tab_perubahan = pd.DataFrame(perubahan)
    tab_perubahan.to_csv(out_dir / f"{args.tag}_perubahan.csv", index=False)

    # ---------- Tabel (3): hasil per jenis degradasi ----------
    per_deg = []
    for dtype in args.types:
        sub = pi[pi.jenis == dtype]
        b = sub[sub.metode == "tanpa_enhancement"][["psnr", "ssim", "cii"]].mean()
        a = sub[sub.metode == "clahe"][["psnr", "ssim", "cii"]].mean()
        per_deg.append({
            "jenis": dtype,
            "label": TYPE_LABEL_ID.get(dtype, dtype),
            "psnr_sebelum": float(b["psnr"]), "psnr_sesudah": float(a["psnr"]),
            "ssim_sebelum": float(b["ssim"]), "ssim_sesudah": float(a["ssim"]),
            "cii_sesudah": float(a["cii"]),
            "delta_psnr": float(a["psnr"] - b["psnr"]),
            "delta_ssim": float(a["ssim"] - b["ssim"]),
            "interpretasi": interpretasi(float(b["psnr"]), float(a["psnr"]),
                                         float(b["ssim"]), float(a["ssim"])),
        })
    tab_deg = pd.DataFrame(per_deg)
    tab_deg.to_csv(out_dir / f"{args.tag}_per_degradasi.csv", index=False)

    # ---------- Tabel (3b): hasil per TINGKAT degradasi utama ----------
    # Inilah rincian yang sesuai Bab 3: satu jenis degradasi (penurunan
    # kontras) pada tiga tingkat keparahan.
    per_tingkat = []
    for grade in args.grades:
        sub = prim[prim.tingkat == grade]
        if sub.empty:
            continue
        b = sub[sub.metode == "tanpa_enhancement"][["mse", "psnr", "ssim", "entropy"]].mean()
        a = sub[sub.metode == "clahe"][["mse", "psnr", "ssim", "entropy", "cii"]].mean()
        d_psnr = float(a["psnr"] - b["psnr"])
        d_ssim = float(a["ssim"] - b["ssim"])
        per_tingkat.append({
            "tingkat": grade,
            "label": grade.capitalize(),
            "parameter": PARAM_LABEL.get((args.primary_type, grade), ""),
            "mse_sebelum": float(b["mse"]), "mse_sesudah": float(a["mse"]),
            "psnr_sebelum": float(b["psnr"]), "psnr_sesudah": float(a["psnr"]),
            "ssim_sebelum": float(b["ssim"]), "ssim_sesudah": float(a["ssim"]),
            "entropy_sebelum": float(b["entropy"]), "entropy_sesudah": float(a["entropy"]),
            "cii_sesudah": float(a["cii"]),
            "delta_psnr": d_psnr, "delta_ssim": d_ssim,
            "interpretasi": interpretasi_tingkat(
                float(b["psnr"]), float(a["psnr"]),
                float(b["ssim"]), float(a["ssim"])),
        })
    tab_tingkat = pd.DataFrame(per_tingkat)
    tab_tingkat.to_csv(out_dir / f"{args.tag}_per_tingkat.csv", index=False)

    # ---------- JSON gabungan ----------
    payload = {
        "tag": args.tag, "csv": args.csv, "split": args.split,
        "n_reference_images": len(refs),
        "clahe": {"clip_limit": args.clip, "tile_grid_size": f"{args.tile}x{args.tile}"},
        "jenis_degradasi": list(args.types), "tingkat": list(args.grades),
        "jenis_utama": args.primary_type,
        "tabel_metode": json.loads(tab_metode.round(4).to_json(orient="records")),
        "tabel_perubahan": json.loads(tab_perubahan.round(4).to_json(orient="records")),
        "tabel_per_degradasi": json.loads(tab_deg.round(4).to_json(orient="records")),
        "tabel_per_tingkat": json.loads(tab_tingkat.round(4).to_json(orient="records")),
    }
    (out_dir / f"{args.tag}_final.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------- panel visual untuk lampiran ----------
    ref0 = refs[0]
    deg0 = degrade(ref0, args.primary_type, "sedang", seed=args.seed)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    panels = [(ref0, "A. Kontrol (referensi)"),
              (deg0, f"B. Terdegradasi ({TYPE_LABEL_ID.get(args.primary_type)}, sedang)"),
              (apply_he(deg0), "C. Histogram Equalization (pembanding)"),
              (apply_clahe(deg0, args.clip, args.tile),
               f"D. CLAHE (clip {args.clip:g}, tile {args.tile}x{args.tile})")]
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("Perbandingan Visual Sebelum dan Sesudah Peningkatan Kontras", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / f"{args.tag}_contoh.png", dpi=140)
    plt.close(fig)

    # ---------- cetak ----------
    def fmt(v, nd=4):
        if isinstance(v, float) and np.isinf(v):
            return "inf"
        return f"{v:.{nd}f}"

    print("\n" + "=" * 92)
    print(f"  (1) PERBANDINGAN KUALITAS CITRA BERDASARKAN METODE  [{args.tag}]")
    print(f"      degradasi: {TYPE_LABEL_ID.get(args.primary_type)} | n = {len(refs)} citra "
          f"x {len(args.grades)} tingkat")
    print("=" * 92)
    print(f"  {'Metode':<28}{'MSE':>11}{'PSNR(dB)':>11}{'SSIM':>9}{'Entropy':>10}"
          f"{'CII':>8}{'Ketajaman':>12}")
    print("-" * 92)
    for r in tab_metode.itertuples():
        print(f"  {r.label:<28}{fmt(r.mse,2):>11}{fmt(r.psnr,2):>11}{fmt(r.ssim):>9}"
              f"{fmt(r.entropy):>10}{fmt(r.cii,3):>8}{fmt(r.sharpness,1):>12}")

    print("\n" + "=" * 92)
    print(f"  (2) PERUBAHAN KUALITAS SEBELUM DAN SESUDAH CLAHE")
    print("=" * 92)
    print(f"  {'Metrik':<14}{'Sebelum':>14}{'Sesudah':>14}{'Perub. absolut':>18}"
          f"{'Perub. persen':>16}")
    print("-" * 92)
    for r in tab_perubahan.itertuples():
        print(f"  {r.metrik:<14}{r.sebelum:>14.4f}{r.sesudah:>14.4f}"
              f"{r.perubahan_absolut:>+18.4f}{r.perubahan_persen:>+15.2f}%")

    print("\n" + "=" * 108)
    print(f"  (3) HASIL BERDASARKAN JENIS DEGRADASI")
    print("=" * 108)
    print(f"  {'Jenis degradasi':<22}{'PSNR seb.':>11}{'PSNR ses.':>11}"
          f"{'SSIM seb.':>11}{'SSIM ses.':>11}  Interpretasi")
    print("-" * 108)
    for r in tab_deg.itertuples():
        print(f"  {r.label:<22}{r.psnr_sebelum:>11.2f}{r.psnr_sesudah:>11.2f}"
              f"{r.ssim_sebelum:>11.4f}{r.ssim_sesudah:>11.4f}  {r.interpretasi}")

    print("\n" + "=" * 118)
    print(f"  (3b) HASIL PER TINGKAT DEGRADASI - {TYPE_LABEL_ID.get(args.primary_type)}")
    print("=" * 118)
    print(f"  {'Tingkat':<10}{'Parameter':<42}{'MSE seb.':>10}{'MSE ses.':>10}"
          f"{'PSNR seb.':>11}{'PSNR ses.':>11}{'SSIM seb.':>11}{'SSIM ses.':>11}")
    print("-" * 118)
    for r in tab_tingkat.itertuples():
        print(f"  {r.label:<10}{r.parameter:<42}{r.mse_sebelum:>10.1f}"
              f"{r.mse_sesudah:>10.1f}{r.psnr_sebelum:>11.2f}{r.psnr_sesudah:>11.2f}"
              f"{r.ssim_sebelum:>11.4f}{r.ssim_sesudah:>11.4f}")
    print("=" * 118)
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
