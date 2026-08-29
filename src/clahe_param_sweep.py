r"""
clahe_param_sweep.py - Tabel "Hasil Pengujian Variasi Parameter CLAHE"
                       (12 kombinasi: clip limit x tile grid size).

DESAIN EKSPERIMEN (sesuai Bab 3 laporan, kelompok A/B/C):
    A  citra referensi berkualitas baik  -> ground truth
    B  A yang didegradasi terkontrol     -> kontrol negatif
    C  CLAHE(B) untuk tiap kombinasi     -> kelompok perlakuan

MSE / PSNR / SSIM dihitung terhadap A (bukan terhadap B), sehingga metrik
punya optimum interior: kombinasi yang paling mengembalikan B ke A menang.
Entropy, CII, dan ketajaman dilaporkan sebagai indikator peningkatan kontras.

Citra referensi dipilih otomatis: hanya citra yang LOLOS quality gate
(kontras >= ambang DAN ketajaman >= ambang) yang dipakai sebagai A, supaya
"ground truth"-nya memang benar-benar berkualitas baik.

PEMILIHAN PARAMETER dilakukan pada SPLIT VALIDASI (bukan test), sesuai
pernyataan di laporan: "data validasi digunakan untuk memilih parameter CLAHE".

Skor pemilihan (composite, dilaporkan transparan di JSON):
    skor = z(PSNR) + z(SSIM) - z(MSE)
yaitu rata-rata z-score dari tiga metrik referensi. CII/entropy dilaporkan
sebagai pendamping, tidak dipakai memaksimalkan (entropy bisa naik oleh noise).

Keluaran (results/clahe_params/<tag>/):
    <tag>_combos.csv        - 12 baris x metrik (SIAP disalin ke tabel laporan)
    <tag>_per_image.csv     - metrik mentah tiap citra x kombinasi
    <tag>_params.json       - rekap + kombinasi terpilih
    <tag>_sweep.png         - grafik PSNR / SSIM / MSE / CII per kombinasi

Contoh:
  py src/clahe_param_sweep.py --csv data/processed_384/metadata.csv ^
      --img_dir data/processed_384/images --split val --sample 400 --tag rsna_val
"""

import argparse
import itertools
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from degrade import (DEGRADATION_GRADES, apply_clahe, degrade, full_metrics)
from quality_gate import REFERENCE_BLUR_MIN, REFERENCE_CONTRAST_MIN


def is_good_reference(img, blur_t, contrast_t):
    """Citra layak jadi referensi kalau kontras DAN ketajaman di atas ambang."""
    return (float(img.std()) >= contrast_t
            and float(cv2.Laplacian(img, cv2.CV_64F).var()) >= blur_t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--sample", type=int, default=400,
                    help="Jumlah citra referensi yang dipakai (0 = semua yang lolos).")
    ap.add_argument("--pool", type=int, default=6000,
                    help="Berapa baris yang discan untuk mencari citra referensi.")
    ap.add_argument("--clips", type=float, nargs="+", default=[1.0, 2.0, 3.0, 4.0])
    ap.add_argument("--tiles", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--degradation", default="contrast",
                    help="Jenis degradasi untuk pemilihan parameter. CLAHE adalah "
                         "metode peningkatan KONTRAS, jadi default 'contrast'.")
    ap.add_argument("--grades", nargs="+", default=DEGRADATION_GRADES,
                    help="Tingkat degradasi yang dirata-ratakan.")
    ap.add_argument("--blur_thresh", type=float, default=REFERENCE_BLUR_MIN,
                    help="Syarat KETAJAMAN citra referensi (bukan ambang gate).")
    ap.add_argument("--contrast_thresh", type=float, default=REFERENCE_CONTRAST_MIN,
                    help="Syarat KONTRAS citra referensi (bukan ambang gate).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adopt_clip", type=float, default=None,
                    help="Kombinasi yang BENAR-BENAR dipakai pipeline (kalau berbeda "
                         "dari yang skornya tertinggi). Dilaporkan terpisah supaya "
                         "pemilihan parameter tetap transparan.")
    ap.add_argument("--adopt_tile", type=int, default=None)
    ap.add_argument("--adopt_reason", default="",
                    help="Alasan kombinasi tersebut yang diadopsi.")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/clahe_params")
    args = ap.parse_args()

    # ---------- kumpulkan citra referensi berkualitas baik ----------
    df = pd.read_csv(args.csv).copy()
    if args.split != "all":
        if "split" not in df.columns:
            raise ValueError(f"{args.csv} tidak punya kolom 'split'. Pakai --split all.")
        df = df[df["split"] == args.split].reset_index(drop=True)
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    if args.pool:
        df = df.head(args.pool)

    img_dir = Path(args.img_dir)
    refs, ref_names = [], []
    target = args.sample if args.sample else len(df)
    print(f"Mencari citra referensi berkualitas baik (kontras >= {args.contrast_thresh}, "
          f"ketajaman >= {args.blur_thresh})...")
    for r in tqdm(df.itertuples(), total=len(df), desc="Menyaring"):
        img = cv2.imread(str(img_dir / r.filename), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if is_good_reference(img, args.blur_thresh, args.contrast_thresh):
            refs.append(img)
            ref_names.append(r.filename)
        if len(refs) >= target:
            break

    if not refs:
        raise SystemExit("Tidak ada citra yang lolos syarat referensi. "
                         "Turunkan --blur_thresh / --contrast_thresh.")
    print(f"  -> {len(refs)} citra referensi terpilih (dari {len(df)} yang discan)")

    combos = list(itertools.product(args.clips, args.tiles))
    print(f"Menguji {len(combos)} kombinasi x {len(args.grades)} tingkat degradasi "
          f"'{args.degradation}' pada {len(refs)} citra...")

    # ---------- sweep ----------
    per_image = []
    for i, (ref, name) in enumerate(tqdm(list(zip(refs, ref_names)), desc="Sweep")):
        for grade in args.grades:
            deg = degrade(ref, args.degradation, grade, seed=args.seed + i)
            m_deg = full_metrics(deg, ref, deg)
            per_image.append({"filename": name, "grade": grade, "clip": None,
                              "tile": None, "kondisi": "tanpa_enhancement", **m_deg})
            for clip, tile in combos:
                enh = apply_clahe(deg, clip, tile)
                m = full_metrics(enh, ref, deg)
                per_image.append({"filename": name, "grade": grade, "clip": clip,
                                  "tile": f"{tile}x{tile}", "kondisi": "clahe", **m})

    pi = pd.DataFrame(per_image)

    # ---------- rekap per kombinasi ----------
    metric_cols = ["mse", "psnr", "ssim", "entropy", "cii", "sharpness", "contrast"]
    agg = (pi[pi.kondisi == "clahe"]
           .groupby(["clip", "tile"], as_index=False)[metric_cols]
           .mean())
    # urutkan sesuai urutan tabel laporan: clip menaik, tile 4 -> 8 -> 16
    tile_order = {f"{t}x{t}": i for i, t in enumerate(args.tiles)}
    agg["_t"] = agg["tile"].map(tile_order)
    agg = agg.sort_values(["clip", "_t"]).drop(columns="_t").reset_index(drop=True)
    agg.insert(0, "no", range(1, len(agg) + 1))

    baseline = pi[pi.kondisi == "tanpa_enhancement"][metric_cols].mean()

    # ---------- skor pemilihan: z(PSNR) + z(SSIM) - z(MSE) ----------
    def z(s):
        sd = s.std(ddof=0)
        return (s - s.mean()) / sd if sd > 1e-12 else s * 0.0

    agg["skor"] = z(agg["psnr"]) + z(agg["ssim"]) - z(agg["mse"])
    # .to_dict() supaya akses kolom "clip" tidak bentrok dengan Series.clip()
    best = agg.loc[agg["skor"].idxmax()].to_dict()

    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out_dir / f"{args.tag}_combos.csv", index=False)
    pi.to_csv(out_dir / f"{args.tag}_per_image.csv", index=False)

    payload = {
        "tag": args.tag,
        "csv": args.csv,
        "split": args.split,
        "n_reference_images": len(refs),
        "degradation": args.degradation,
        "grades": list(args.grades),
        "clips": list(args.clips),
        "tiles": list(args.tiles),
        "thresholds_referensi": {"contrast_std": args.contrast_thresh,
                                 "blur_var_laplacian": args.blur_thresh},
        "baseline_tanpa_enhancement": {k: round(float(baseline[k]), 4) for k in metric_cols},
        "kombinasi": [
            {"no": int(r.no), "clip": float(r.clip), "tile": r.tile,
             "mse": round(float(r.mse), 3), "psnr": round(float(r.psnr), 3),
             "ssim": round(float(r.ssim), 4), "entropy": round(float(r.entropy), 4),
             "cii": round(float(r.cii), 4), "sharpness": round(float(r.sharpness), 2),
             "contrast": round(float(r.contrast), 3), "skor": round(float(r.skor), 4)}
            for r in agg.itertuples()
        ],
        "terpilih": {"clip": float(best["clip"]), "tile": best["tile"],
                     "mse": round(float(best["mse"]), 3),
                     "psnr": round(float(best["psnr"]), 3),
                     "ssim": round(float(best["ssim"]), 4),
                     "entropy": round(float(best["entropy"]), 4),
                     "cii": round(float(best["cii"]), 4),
                     "sharpness": round(float(best["sharpness"]), 2),
                     "skor": round(float(best["skor"]), 4)},
        "kriteria_pemilihan": "skor = z(PSNR) + z(SSIM) - z(MSE) terhadap citra referensi",
    }

    # ---------- kombinasi yang diadopsi pipeline (kalau ditentukan) ----------
    if args.adopt_clip is not None and args.adopt_tile is not None:
        tile_str = f"{args.adopt_tile}x{args.adopt_tile}"
        sel = agg[(agg["clip"] == args.adopt_clip) & (agg["tile"] == tile_str)]
        if len(sel):
            a = sel.iloc[0].to_dict()
            payload["diadopsi"] = {
                "clip": float(a["clip"]), "tile": a["tile"],
                "mse": round(float(a["mse"]), 3), "psnr": round(float(a["psnr"]), 3),
                "ssim": round(float(a["ssim"]), 4),
                "entropy": round(float(a["entropy"]), 4),
                "cii": round(float(a["cii"]), 4),
                "sharpness": round(float(a["sharpness"]), 2),
                "skor": round(float(a["skor"]), 4),
                "peringkat_skor": int((agg["skor"] > a["skor"]).sum()) + 1,
                "alasan": args.adopt_reason,
                "lebih_baik_dari_tanpa_enhancement": {
                    "mse": bool(a["mse"] < baseline["mse"]),
                    "psnr": bool(a["psnr"] > baseline["psnr"]),
                    "ssim": bool(a["ssim"] > baseline["ssim"]),
                    "cii": bool(a["cii"] > 1.0),
                },
            }
            print(f"\n  DIADOPSI PIPELINE: clip {a['clip']:g}, tile {a['tile']} "
                  f"(peringkat skor ke-{payload['diadopsi']['peringkat_skor']} "
                  f"dari {len(agg)})")
            print(f"     PSNR {a['psnr']:.2f} dB | SSIM {a['ssim']:.4f} | "
                  f"MSE {a['mse']:.2f} | CII {a['cii']:.3f}")
            if args.adopt_reason:
                print(f"     Alasan: {args.adopt_reason}")
    (out_dir / f"{args.tag}_params.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------- grafik ----------
    labels = [f"c{r.clip:g}\n{r.tile}" for r in agg.itertuples()]
    x = np.arange(len(agg))
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    for ax, key, title, base in [
        (axes[0], "psnr", "PSNR (dB) - makin tinggi makin baik", baseline["psnr"]),
        (axes[1], "ssim", "SSIM - makin mendekati 1 makin baik", baseline["ssim"]),
        (axes[2], "mse", "MSE - makin rendah makin baik", baseline["mse"]),
        (axes[3], "cii", "CII - kontras lokal vs citra terdegradasi", 1.0),
    ]:
        ax.bar(x, agg[key], color="#2a9d8f")
        ax.axhline(base, color="crimson", ls="--", lw=1.6,
                   label="tanpa enhancement" if key != "cii" else "CII = 1")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.legend(fontsize=8)
    fig.suptitle(f"Sweep parameter CLAHE [{args.tag}] - degradasi '{args.degradation}', "
                 f"n={len(refs)} citra referensi", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / f"{args.tag}_sweep.png", dpi=140)
    plt.close(fig)

    # ---------- cetak tabel siap salin ----------
    print("\n" + "=" * 96)
    print(f"  HASIL PENGUJIAN VARIASI PARAMETER CLAHE  [{args.tag}]")
    print(f"  n = {len(refs)} citra referensi | degradasi = {args.degradation} "
          f"({', '.join(args.grades)}) | split = {args.split}")
    print("=" * 96)
    print(f"  {'No':<4}{'Clip':<7}{'Tile':<8}{'MSE':>10}{'PSNR(dB)':>10}{'SSIM':>9}"
          f"{'Entropy':>10}{'CII':>8}{'Ketajaman':>12}{'Skor':>9}")
    print("-" * 96)
    for r in agg.itertuples():
        print(f"  {r.no:<4}{r.clip:<7g}{r.tile:<8}{r.mse:>10.2f}{r.psnr:>10.2f}"
              f"{r.ssim:>9.4f}{r.entropy:>10.4f}{r.cii:>8.3f}{r.sharpness:>12.1f}"
              f"{r.skor:>9.3f}")
    print("-" * 96)
    print(f"  {'--':<4}{'tanpa enhancement (kontrol negatif)':<15}"
          f"{'':<0}{baseline['mse']:>13.2f}{baseline['psnr']:>10.2f}"
          f"{baseline['ssim']:>9.4f}{baseline['entropy']:>10.4f}"
          f"{baseline['cii']:>8.3f}{baseline['sharpness']:>12.1f}")
    print("=" * 96)
    print(f"  TERPILIH: clip limit = {best['clip']:g}, tile grid size = {best['tile']}")
    print(f"            PSNR {best['psnr']:.2f} dB | SSIM {best['ssim']:.4f} | "
          f"MSE {best['mse']:.2f} | entropy {best['entropy']:.4f} | "
          f"CII {best['cii']:.3f}")
    print("=" * 96)
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
