r"""
clahe_stats.py - Uji statistik berpasangan untuk Stage 1 (sebelum vs sesudah CLAHE).

Membaca <tag>_per_image.csv keluaran clahe_final_eval.py, lalu menghasilkan
data untuk dua tabel Bab 4:

  (1) Tabel Hasil Uji Normalitas
      Shapiro-Wilk pada tiap metrik, kondisi sebelum & sesudah CLAHE.

  (2) Tabel Hasil Uji Beda Kualitas Citra
      - Data berpasangan (citra yang SAMA diukur sebelum & sesudah CLAHE).
      - Kalau SELISIH berdistribusi normal  -> paired samples t-test
        effect size = Cohen's dz  = mean(d) / sd(d)
      - Kalau tidak normal                  -> Wilcoxon signed-rank test
        effect size = matched-pairs rank-biserial correlation r
      Taraf signifikansi alpha = 0,05.

Catatan metodologis (penting untuk dipertahankan saat sidang):
  Uji normalitas untuk memilih paired t-test vs Wilcoxon dilakukan pada
  SELISIH berpasangan (d = sesudah - sebelum), bukan pada tiap kelompok
  secara terpisah - itu asumsi yang benar untuk uji berpasangan.
  Nilai Shapiro-Wilk tiap kelompok tetap dilaporkan karena diminta tabel.

  Shapiro-Wilk kurang andal untuk n sangat besar (hampir selalu menolak
  normalitas). Kalau n > --sw_max, uji dijalankan pada subsampel acak
  berukuran --sw_max dan hal ini dicatat di JSON keluaran.

Keluaran (results/clahe_stats/<tag>/):
  <tag>_normalitas.csv
  <tag>_uji_beda.csv
  <tag>_stats.json

Contoh:
  py src/clahe_stats.py --per_image results/clahe_final/rsna_test/rsna_test_per_image.csv ^
      --tag rsna_test
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from degrade import METRIC_KEYS, METRIC_LABEL_ID

ALPHA = 0.05


def shapiro_safe(x, sw_max, seed=42):
    """Shapiro-Wilk; subsample kalau n terlalu besar. Return (W, p, n_dipakai)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n_full = len(x)
    if n_full < 3:
        return float("nan"), float("nan"), n_full
    if n_full > sw_max:
        rng = np.random.default_rng(seed)
        x = rng.choice(x, size=sw_max, replace=False)
    if np.allclose(x, x[0]):          # konstan -> Shapiro tidak terdefinisi
        return float("nan"), float("nan"), len(x)
    w, p = stats.shapiro(x)
    return float(w), float(p), len(x)


def kategori_effect_size(v, jenis):
    """Kategori Cohen (1988) untuk dz, atau konvensi umum untuk rank-biserial."""
    a = abs(v)
    if jenis == "cohen_dz":
        if a < 0.2:
            return "sangat kecil"
        if a < 0.5:
            return "kecil"
        if a < 0.8:
            return "sedang"
        return "besar"
    # rank-biserial
    if a < 0.1:
        return "sangat kecil"
    if a < 0.3:
        return "kecil"
    if a < 0.5:
        return "sedang"
    return "besar"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_image", required=True,
                    help="CSV keluaran clahe_final_eval.py")
    ap.add_argument("--jenis", default="contrast",
                    help="Jenis degradasi yang diuji (fokus utama CLAHE).")
    ap.add_argument("--tingkat", nargs="+", default=None,
                    help="Batasi tingkat degradasi; default semua.")
    ap.add_argument("--sw_max", type=int, default=2000,
                    help="Batas n untuk Shapiro-Wilk (di atas ini disubsampel).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/clahe_stats")
    args = ap.parse_args()

    pi = pd.read_csv(args.per_image)
    pi = pi[pi["jenis"] == args.jenis]
    if args.tingkat:
        pi = pi[pi["tingkat"].isin(args.tingkat)]
    if pi.empty:
        raise SystemExit(f"Tidak ada baris untuk jenis='{args.jenis}'.")

    key_cols = ["filename", "jenis", "tingkat"]
    before = (pi[pi.metode == "tanpa_enhancement"]
              .set_index(key_cols)[METRIC_KEYS].sort_index())
    after = (pi[pi.metode == "clahe"]
             .set_index(key_cols)[METRIC_KEYS].sort_index())
    common = before.index.intersection(after.index)
    before, after = before.loc[common], after.loc[common]
    n_pairs = len(common)
    print(f"Uji berpasangan pada {n_pairs} pasang citra "
          f"(jenis={args.jenis}, tingkat={sorted(pi['tingkat'].unique())})")

    norm_rows, beda_rows = [], []
    for k in METRIC_KEYS:
        b = before[k].to_numpy(dtype=float)
        a = after[k].to_numpy(dtype=float)
        ok = np.isfinite(b) & np.isfinite(a)
        b, a = b[ok], a[ok]
        d = a - b

        # ---- (1) uji normalitas: tiap kelompok + selisih ----
        for kondisi, arr in [("Sebelum CLAHE", b), ("Sesudah CLAHE", a),
                             ("Selisih (sesudah - sebelum)", d)]:
            w, p, n_used = shapiro_safe(arr, args.sw_max, args.seed)
            norm_rows.append({
                "metrik": METRIC_LABEL_ID[k], "key": k, "kondisi": kondisi,
                "shapiro_w": w, "p": p, "n_diuji": n_used,
                "distribusi": ("tidak dapat diuji" if not np.isfinite(p)
                               else ("Normal" if p > ALPHA else "Tidak normal")),
            })

        # ---- (2) pilih uji berdasarkan normalitas SELISIH ----
        w_d, p_d, _ = shapiro_safe(d, args.sw_max, args.seed)
        normal_diff = np.isfinite(p_d) and p_d > ALPHA

        if normal_diff:
            uji = "Paired samples t-test"
            stat, pval = stats.ttest_rel(a, b)
            sd = d.std(ddof=1)
            es = float(d.mean() / sd) if sd > 1e-12 else float("nan")
            es_name = "Cohen's dz"
        else:
            uji = "Wilcoxon signed-rank test"
            nz = d[d != 0]
            if len(nz) == 0:
                stat, pval, es = float("nan"), float("nan"), 0.0
            else:
                stat, pval = stats.wilcoxon(a, b, zero_method="wilcox",
                                            alternative="two-sided")
                # rank-biserial = (W+ - W-) / (W+ + W-)
                r_abs = stats.rankdata(np.abs(nz))
                w_pos = float(r_abs[nz > 0].sum())
                w_neg = float(r_abs[nz < 0].sum())
                tot = w_pos + w_neg
                es = float((w_pos - w_neg) / tot) if tot > 0 else float("nan")
            es_name = "Rank-biserial r"

        arah = "meningkat" if float(np.mean(d)) > 0 else "menurun"
        signif = np.isfinite(pval) and pval < ALPHA
        beda_rows.append({
            "metrik": METRIC_LABEL_ID[k], "key": k,
            "sebelum": float(np.mean(b)), "sebelum_sd": float(np.std(b, ddof=1)),
            "sesudah": float(np.mean(a)), "sesudah_sd": float(np.std(a, ddof=1)),
            "selisih": float(np.mean(d)),
            "uji": uji, "statistik": float(stat), "p": float(pval),
            "effect_size": es, "effect_size_jenis": es_name,
            "effect_size_kategori": kategori_effect_size(es, "cohen_dz" if normal_diff
                                                         else "rank_biserial"),
            "n_pasangan": int(len(d)),
            "interpretasi": (f"{'Signifikan' if signif else 'Tidak signifikan'} "
                             f"(p {'<' if signif else '>='} 0,05); nilai {arah}"),
        })

    tab_norm = pd.DataFrame(norm_rows)
    tab_beda = pd.DataFrame(beda_rows)

    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    tab_norm.to_csv(out_dir / f"{args.tag}_normalitas.csv", index=False)
    tab_beda.to_csv(out_dir / f"{args.tag}_uji_beda.csv", index=False)
    (out_dir / f"{args.tag}_stats.json").write_text(json.dumps({
        "tag": args.tag, "per_image": args.per_image, "jenis_degradasi": args.jenis,
        "n_pasangan": n_pairs, "alpha": ALPHA, "shapiro_subsample_max": args.sw_max,
        "catatan": ("Pemilihan paired t-test vs Wilcoxon didasarkan pada normalitas "
                    "SELISIH berpasangan (d = sesudah - sebelum)."),
        "tabel_normalitas": json.loads(tab_norm.to_json(orient="records")),
        "tabel_uji_beda": json.loads(tab_beda.to_json(orient="records")),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------- cetak ----------
    def pfmt(p):
        if not np.isfinite(p):
            return "-"
        return "< 0,001" if p < 0.001 else f"{p:.4f}".replace(".", ",")

    print("\n" + "=" * 92)
    print(f"  (1) HASIL UJI NORMALITAS (Shapiro-Wilk)  [{args.tag}]   alpha = 0,05")
    print("=" * 92)
    print(f"  {'Metrik':<12}{'Kondisi':<30}{'Statistik W':>13}{'Nilai p':>12}"
          f"{'Distribusi':>18}")
    print("-" * 92)
    for r in tab_norm.itertuples():
        w = "-" if not np.isfinite(r.shapiro_w) else f"{r.shapiro_w:.4f}"
        print(f"  {r.metrik:<12}{r.kondisi:<30}{w:>13}{pfmt(r.p):>12}"
              f"{r.distribusi:>18}")

    print("\n" + "=" * 118)
    print(f"  (2) HASIL UJI BEDA KUALITAS CITRA (berpasangan, n = {n_pairs})")
    print("=" * 118)
    print(f"  {'Metrik':<12}{'Sebelum':>12}{'Sesudah':>12}{'Uji':<26}"
          f"{'Statistik':>14}{'p':>10}{'Effect size':>14}{'Kategori':>13}")
    print("-" * 118)
    for r in tab_beda.itertuples():
        print(f"  {r.metrik:<12}{r.sebelum:>12.4f}{r.sesudah:>12.4f}{r.uji:<26}"
              f"{r.statistik:>14.3f}{pfmt(r.p):>10}{r.effect_size:>14.4f}"
              f"{r.effect_size_kategori:>13}")
    print("=" * 118)
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
