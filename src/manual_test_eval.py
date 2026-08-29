r"""
manual_test_eval.py - Mengolah hasil pengujian manual sistem pada data rumah sakit.

Pengujian manual dilakukan dengan menjalankan citra CT satu per satu melalui
sistem web, lalu mencatat hasil klasifikasi ke dalam confusion matrix. Script
ini menghitung seluruh metrik beserta interval kepercayaannya, dan
membandingkannya dengan hasil pengujian otomatis pada data uji internal.

INTERVAL KEPERCAYAAN
  Memakai metode Wilson score, bukan pendekatan normal biasa. Wilson lebih
  tepat untuk proporsi yang mendekati 0 atau 1 - misalnya sensitivity 98%
  dengan hanya 26 kasus negatif palsu - karena batasnya tidak pernah keluar
  dari rentang 0-1 dan tetap akurat pada n kecil (Wilson, 1927; Brown,
  Cai & DasGupta, 2001).

CATATAN PENTING TENTANG "SUCCESS RATE"
  Bab 3 mendefinisikan success rate untuk menilai KESTABILAN sistem selama
  100 kali pengujian berulang, yaitu berapa kali sistem berhasil menghasilkan
  keluaran tanpa gagal. Nilai yang dihitung di sini adalah proporsi prediksi
  yang BENAR, sehingga secara matematis identik dengan accuracy. Keduanya
  tidak boleh dipertukarkan begitu saja, dan perbedaan itu dilaporkan
  eksplisit pada keluaran.

Contoh:
  py src/manual_test_eval.py --tp 1474 --tn 1361 --fp 139 --fn 26 \
      --sumber "RS Hj. Siti Muniroh (RSISM)" --tag rsism_manual
"""

import argparse
import json
import math
from pathlib import Path


def wilson(k, n, z=1.959963985):
    """Interval kepercayaan 95% Wilson score untuk proporsi k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    tengah = (p + z * z / (2 * n)) / d
    lebar = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, tengah - lebar), min(1.0, tengah + lebar))


def metrik(tp, tn, fp, fn):
    n = tp + tn + fp + fn
    pos, neg = tp + fn, tn + fp
    sens = tp / pos if pos else float("nan")
    spec = tn / neg if neg else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    acc = (tp + tn) / n if n else float("nan")
    f1 = (2 * prec * sens / (prec + sens)
          if prec + sens > 0 else float("nan"))
    return {
        "n": n, "n_positif": pos, "n_negatif": neg,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": acc, "accuracy_ci95": wilson(tp + tn, n),
        "sensitivity": sens, "sensitivity_ci95": wilson(tp, pos),
        "specificity": spec, "specificity_ci95": wilson(tn, neg),
        "precision": prec, "precision_ci95": wilson(tp, tp + fp),
        "npv": npv, "npv_ci95": wilson(tn, tn + fn),
        "f1": f1,
        "balanced_accuracy": (sens + spec) / 2,
        "error_rate": 1 - acc,
        "total_kesalahan": fp + fn,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--tn", type=int, required=True)
    ap.add_argument("--fp", type=int, required=True)
    ap.add_argument("--fn", type=int, required=True)
    ap.add_argument("--sumber", default="data rumah sakit")
    ap.add_argument("--pembanding", default=None,
                    help="JSON hasil eval_ablation (pengujian otomatis) untuk "
                         "dibandingkan, mis. results/ablation/A_rsna.json")
    ap.add_argument("--target_success", type=float, default=0.98,
                    help="Target success rate pada Bab 3.")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/manual_test")
    args = ap.parse_args()

    m = metrik(args.tp, args.tn, args.fp, args.fn)

    pemb = None
    if args.pembanding and Path(args.pembanding).exists():
        d = json.loads(Path(args.pembanding).read_text(encoding="utf-8"))
        a = d.get("at_0.5", {})
        pemb = {
            "sumber": d.get("csv", args.pembanding),
            "n": d.get("n_samples"), "auc": d.get("auc"),
            "sensitivity": a.get("sens"), "specificity": a.get("spec"),
            "accuracy": ((a.get("tp", 0) + a.get("tn", 0)) / d["n_samples"]
                         if d.get("n_samples") else None),
            "tp": a.get("tp"), "tn": a.get("tn"),
            "fp": a.get("fp"), "fn": a.get("fn"),
        }

    payload = {
        "tag": args.tag, "sumber_data": args.sumber,
        "jenis_pengujian": "manual, citra dijalankan satu per satu melalui sistem web",
        "metrik": m,
        "pembanding_otomatis": pemb,
        "catatan_success_rate": (
            "Nilai success rate di sini dihitung sebagai proporsi prediksi yang "
            "benar sehingga identik dengan accuracy. Definisi pada Bab 3 "
            "mengukur kestabilan sistem selama pengujian berulang, yaitu "
            "seberapa sering sistem berhasil menghasilkan keluaran. Kedua "
            "besaran itu berbeda dan tidak dapat dipertukarkan."),
        "target_bab3": args.target_success,
        "memenuhi_target": bool(m["accuracy"] >= args.target_success),
    }

    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}_manual.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def pk(v, ci=None):
        s = f"{v * 100:.2f}%"
        if ci:
            s += f"  [{ci[0] * 100:.2f}% – {ci[1] * 100:.2f}%]"
        return s

    print("=" * 86)
    print(f"  PENGUJIAN MANUAL SISTEM  [{args.tag}]")
    print(f"  Sumber data: {args.sumber}")
    print("=" * 86)
    print(f"  n = {m['n']:,}  ({m['n_positif']:,} perdarahan / "
          f"{m['n_negatif']:,} nonperdarahan)")
    print(f"  TP={m['tp']:,}  TN={m['tn']:,}  FP={m['fp']:,}  FN={m['fn']:,}")
    print("-" * 86)
    print(f"  {'Metrik':<22}{'Nilai':<12}{'IK 95% (Wilson)'}")
    print("-" * 86)
    for nama, k in [("Accuracy", "accuracy"), ("Sensitivity", "sensitivity"),
                    ("Specificity", "specificity"), ("Precision (PPV)", "precision"),
                    ("NPV", "npv")]:
        print(f"  {nama:<22}{m[k] * 100:>7.2f}%    "
              f"[{m[k + '_ci95'][0] * 100:.2f}% – {m[k + '_ci95'][1] * 100:.2f}%]")
    print(f"  {'F1-score':<22}{m['f1']:>8.4f}")
    print(f"  {'Balanced accuracy':<22}{m['balanced_accuracy'] * 100:>7.2f}%")
    print(f"  {'Error rate':<22}{m['error_rate'] * 100:>7.2f}%")
    print("-" * 86)
    if pemb:
        print("  PERBANDINGAN DENGAN PENGUJIAN OTOMATIS (data uji internal)")
        print(f"  {'':<22}{'Manual':>12}{'Otomatis':>12}{'Selisih':>12}")
        for nama, k in [("Accuracy", "accuracy"), ("Sensitivity", "sensitivity"),
                        ("Specificity", "specificity")]:
            if pemb.get(k) is None:
                continue
            print(f"  {nama:<22}{m[k] * 100:>11.2f}%{pemb[k] * 100:>11.2f}%"
                  f"{(m[k] - pemb[k]) * 100:>+11.2f}%")
        print(f"  {'Jumlah citra':<22}{m['n']:>12,}{pemb['n']:>12,}")
    print("=" * 86)
    print(f"  Target Bab 3 success rate >= {args.target_success * 100:.0f}%: "
          f"{'TERPENUHI' if payload['memenuhi_target'] else 'BELUM TERPENUHI'} "
          f"(accuracy {m['accuracy'] * 100:.2f}%)")
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
