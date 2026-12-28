r"""
pasien_baru_dan_persen.py - Dua hitung ulang dari prediksi TERSIMPAN (tidak ada model dijalankan).

1. Model A dan B pada irisan uji yang pasiennya tidak ada di data latih MAUPUN validasi.
2. Aturan persentase (>=5%, >=10% irisan positif) vs >=3 irisan, HANYA pasien validasi.
Aturan utama tetap >= 3 irisan (KUNCI.json); data uji 1.319 pasien tidak dibaca.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from manual_test_eval import wilson
from patient_eval_rules import auc_bobot

N, OUT = 10000, Path("results/uji_lanjutan")
CAL_A, CAL_B, THR_A, THR_B = 0.464685, 1.825964, 0.5, 0.3107      # sama dengan deploy_model/app.py
ik = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]


def bobot(lp):
    """Bootstrap pasien, terstratifikasi label pasien, seed 42 (sama dengan smc_eval_bersih.py)."""
    rng = np.random.default_rng(42); C = np.zeros((N, len(lp)))
    for c in (0, 1):
        i = np.where(lp == c)[0]; C[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), N)
    return C


def pasien_baru():
    m = pd.read_csv("data/processed_384/metadata.csv")
    s = pd.read_csv("results/patient_census/rsna_40k/rsna_40k_slice_patient.csv")
    m["pat"] = m.filename.map(dict(zip(s.filename, s.patient))); assert m.pat.notna().all()
    a, b = (np.load(f"results/ablation/{k}_rsna_probs.npz") for k in "AB")
    t = m[m.split == "test"].reset_index(drop=True)
    assert (a["y"] == t.label).all() and (b["y"] == t.label).all()
    t["pa"] = a["p"]; pb = np.clip(b["p"].astype(float), 1e-12, 1 - 1e-7)
    t["pb"] = 1 / (1 + np.exp(-(CAL_A * np.log(pb / (1 - pb)) + CAL_B)))
    q = t[~t.pat.isin(set(m[m.split != "test"].pat))]
    kode, pas = pd.factorize(q.pat); y = q.label.to_numpy(); lp = q.groupby(kode).label.max().to_numpy()
    r = {"irisan": len(q), "pasien": len(pas), "perdarahan": int(y.sum()), "nonperdarahan": int((1 - y).sum())}
    W = bobot(lp)[:, kode]
    for k, kol, thr in (("Model A", "pa", THR_A), ("Model B", "pb", THR_B)):
        p = q[kol].to_numpy(); pos = p >= thr; d = {"ambang": thr}
        d.update(TP=int((pos & (y == 1)).sum()), TN=int((~pos & (y == 0)).sum()), FP=int((pos & (y == 0)).sum()), FN=int((~pos & (y == 1)).sum()))
        for n, kl, ben in (("sensitivitas", 1, pos), ("spesifisitas", 0, ~pos)):
            w = W * (y == kl); d[n] = [float(ben[y == kl].mean()), *ik((w * ben).sum(1) / w.sum(1))]
        d["auc"] = [float(roc_auc_score(y, p)), *ik(auc_bobot(y, p, W))]; r[k] = d
    return r


def persen():
    d = pd.read_csv("results/patient_eval/val_anonim_pasien.csv"); y = d.label.to_numpy() == 1; f = d.n_pos_sistem / d.n_slice
    W, r, H = bobot(d.label.to_numpy()), {"pasien": len(d), "positif": int(y.sum())}, {}
    for n, pos in ((">=3 irisan (dipakai)", d.n_pos_sistem >= 3), (">=5% irisan", f >= .05), (">=10% irisan", f >= .10)):
        pos = H[n] = pos.to_numpy(); tp, fn, fp, tn = (int(x.sum()) for x in (pos & y, ~pos & y, pos & ~y, ~pos & ~y))
        r[n] = dict(TP=tp, TN=tn, FP=fp, FN=fn, sensitivitas=[tp / (tp + fn), *wilson(tp, tp + fn)], spesifisitas=[tn / (tn + fp), *wilson(tn, tn + fp)])
    dasar = H[">=3 irisan (dipakai)"]
    assert (dasar == (d.pred_sistem == 1)).all()
    for n in list(H)[1:]:
        for s, kl, v in (("selisih_sens", y, 1), ("selisih_spes", ~y, -1)):
            z = v * (H[n].astype(int) - dasar); w = W * kl
            r[n][s] = [float(z[kl].mean()), *ik((w * z).sum(1) / w.sum(1))]
        r[n]["keputusan_beda"] = int((H[n] != dasar).sum())
    return r


if __name__ == "__main__":
    h = {"catatan": f"IK: bootstrap per pasien {N}x seed 42; proporsi per pasien memakai Wilson. Tidak ada model dijalankan.",
         "pasien_di_luar_latih_dan_validasi": pasien_baru(), "aturan_persentase_validasi": persen()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pasien_baru_dan_persen.json").write_text(json.dumps(h, indent=1), encoding="utf-8"); print(json.dumps(h, indent=1))
