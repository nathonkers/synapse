r"""
leak_check.py - Mengukur DAMPAK kebocoran pasien terhadap hasil evaluasi.

Latar belakang:
  build_subset.py membagi data secara acak PER SLICE, bukan per pasien.
  patient_census.py membuktikan ada pasien yang slice-nya muncul di data latih
  sekaligus data uji. Pertanyaan berikutnya yang harus dijawab jujur dalam
  laporan: SEBERAPA BESAR kebocoran itu menggelembungkan hasil?

Cara menjawabnya tanpa melatih ulang model:
  pisahkan slice data uji menjadi dua kelompok -
    (a) slice dari pasien yang PERNAH muncul di data latih  -> berpotensi bocor
    (b) slice dari pasien yang BELUM pernah muncul          -> bebas kebocoran
  lalu bandingkan AUC keduanya. Kalau AUC kelompok (b) tidak lebih rendah,
  kebocoran tersebut tidak menggelembungkan hasil, dan angka yang dilaporkan
  masih dapat dipertahankan - meskipun klaim "pembagian berbasis pasien" pada
  metode tetap harus dikoreksi.

Masukan:
  --slice_patient : <tag>_slice_patient.csv keluaran patient_census.py
  --probs         : .npz berisi y & p keluaran eval_ablation.py / eval_conditions.py

Keluaran (results/leak_check/<tag>/):
  <tag>_leak.json  - jumlah pasien + AUC tiap kelompok
  <tag>_roc.png    - kurva ROC kedua kelompok

Contoh:
  py src/leak_check.py ^
      --slice_patient results/patient_census/rsna_40k/rsna_40k_slice_patient.csv ^
      --probs results/ablation/A_rsna_probs.npz --split test --tag rsna_modelA
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def bootstrap_ci(y, p, n_boot=2000, seed=42):
    """IK 95% AUC via bootstrap stratified."""
    rng = np.random.default_rng(seed)
    ipos, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(ipos) == 0 or len(ineg) == 0:
        return [float("nan"), float("nan")]
    draws = []
    for _ in range(n_boot):
        bi = np.concatenate([rng.choice(ipos, len(ipos), replace=True),
                             rng.choice(ineg, len(ineg), replace=True)])
        draws.append(roc_auc_score(y[bi], p[bi]))
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice_patient", required=True)
    ap.add_argument("--probs", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/leak_check")
    args = ap.parse_args()

    sp = pd.read_csv(args.slice_patient)
    d = np.load(args.probs, allow_pickle=True)
    y, p = np.asarray(d["y"]).ravel(), np.asarray(d["p"]).ravel()

    ev = sp[sp["split"] == args.split].reset_index(drop=True)
    if len(ev) != len(y):
        raise SystemExit(
            f"Jumlah baris tidak cocok: {len(ev)} slice split '{args.split}' "
            f"vs {len(y)} probabilitas. Pastikan .npz berasal dari split yang sama.")
    if not (ev["label"].values == y).all():
        raise SystemExit("Urutan label tidak cocok antara CSV dan .npz.")

    train_pat = set(sp[sp["split"] == args.train_split]["patient"].astype(str))
    seen = ev["patient"].astype(str).isin(train_pat).values

    kelompok = {
        "seluruh_data_uji": np.ones(len(y), bool),
        "pasien_pernah_dilatih": seen,
        "pasien_baru_bebas_bocor": ~seen,
    }
    label_id = {
        "seluruh_data_uji": "Seluruh data uji",
        "pasien_pernah_dilatih": "Slice dari pasien yang pernah dilatih",
        "pasien_baru_bebas_bocor": "Slice dari pasien baru (bebas kebocoran)",
    }

    hasil = {}
    for k, m in kelompok.items():
        yy, pp = y[m], p[m]
        if len(np.unique(yy)) < 2:
            hasil[k] = {"n": int(m.sum()), "auc": None}
            continue
        hasil[k] = {
            "label": label_id[k],
            "n_slice": int(m.sum()),
            "n_pasien": int(ev.loc[m, "patient"].nunique()),
            "n_positif": int(yy.sum()),
            "n_negatif": int((yy == 0).sum()),
            "auc": float(roc_auc_score(yy, pp)),
            "auc_ci95": bootstrap_ci(yy, pp, args.n_boot, args.seed),
        }

    a = hasil["pasien_pernah_dilatih"]["auc"]
    b = hasil["pasien_baru_bebas_bocor"]["auc"]
    selisih = (b - a) if (a is not None and b is not None) else None
    if selisih is None:
        kesimpulan = "tidak dapat disimpulkan"
    elif selisih >= -0.005:
        kesimpulan = ("Kebocoran pasien TIDAK menggelembungkan hasil: AUC pada "
                      "pasien yang belum pernah dilatih tidak lebih rendah "
                      "daripada pada pasien yang pernah dilatih.")
    else:
        kesimpulan = ("Kebocoran pasien BERPOTENSI menggelembungkan hasil: AUC "
                      "pada pasien baru lebih rendah. Pembagian ulang berbasis "
                      "pasien dan pelatihan ulang model diperlukan.")

    payload = {
        "tag": args.tag, "slice_patient": args.slice_patient, "probs": args.probs,
        "split": args.split,
        "pasien_uji_total": int(ev["patient"].nunique()),
        "pasien_uji_pernah_dilatih": int(ev.loc[seen, "patient"].nunique()),
        "pasien_uji_baru": int(ev.loc[~seen, "patient"].nunique()),
        "kelompok": hasil,
        "selisih_auc_baru_minus_pernah": selisih,
        "kesimpulan": kesimpulan,
    }

    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}_leak.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    for k, color in zip(kelompok, ["#264653", "#e76f51", "#2a9d8f"]):
        h = hasil[k]
        if h.get("auc") is None:
            continue
        m = kelompok[k]
        fpr, tpr, _ = roc_curve(y[m], p[m])
        ax.plot(fpr, tpr, lw=2, color=color,
                label=f"{h['label']}\nn={h['n_slice']:,} | AUC = {h['auc']:.4f}")
    ax.plot([0, 1], [0, 1], ls="--", color="gray", alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Dampak kebocoran pasien terhadap AUC", fontsize=11)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"{args.tag}_roc.png", dpi=150)
    plt.close(fig)

    print("\n" + "=" * 84)
    print(f"  DAMPAK KEBOCORAN PASIEN  [{args.tag}]")
    print("=" * 84)
    print(f"  Pasien pada data uji : {payload['pasien_uji_total']:,}")
    print(f"    pernah dilatih     : {payload['pasien_uji_pernah_dilatih']:,}")
    print(f"    benar-benar baru   : {payload['pasien_uji_baru']:,}")
    print("-" * 84)
    print(f"  {'Kelompok':<44}{'n':>8}{'AUC':>9}{'IK 95%':>22}")
    for k in kelompok:
        h = hasil[k]
        if h.get("auc") is None:
            continue
        ci = f"[{h['auc_ci95'][0]:.4f}; {h['auc_ci95'][1]:.4f}]"
        print(f"  {h['label']:<44}{h['n_slice']:>8,}{h['auc']:>9.4f}{ci:>22}")
    print("-" * 84)
    print(f"  {kesimpulan}")
    print("=" * 84)
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
