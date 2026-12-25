r"""
smc_eval_bersih.py - Hitung ulang metrik Model A dan B pada citra RSUD SMC tanpa citra bermasalah.

Memakai probabilitas LAMA (results/ablation/*_rs_probs.npz); tidak ada inferensi, pelatihan,
atau perubahan ambang. Himpunan:
  lama_604    : semua citra
  bersih_575  : tanpa 10 citra yang berkas aslinya sudah tidak ada di folder SMC, dan tanpa 19 salinan
  unik_585    : hanya tanpa 19 salinan
IK 95%: bootstrap per PASIEN, terstratifikasi label pasien, 10.000 ulangan.

  py src/smc_eval_bersih.py      (butuh drive F: untuk labels.csv dan pengecekan salinan)
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from patient_eval_rules import auc_bobot

RS = Path("F:/CT SCAN ONLY/DATASET_RS")
SMC = Path("F:/RSUD SMC Singaparna")
CAL_A, CAL_B, THR_B = 0.464685, 1.825964, 0.3107      # sama dengan deploy_model/app.py
N = 10000


def main():
    d = pd.read_csv(RS / "labels.csv", encoding="utf-8-sig")
    a, b = (np.load(f"results/ablation/{m}_rs_probs.npz") for m in "AB")
    assert (a["y"] == d.label).all() and (b["y"] == d.label).all()
    d["pa"], pb = a["p"], np.clip(b["p"].astype(float), 1e-12, 1 - 1e-7)
    d["pb"] = b["p"]
    d["pb_kal"] = 1 / (1 + np.exp(-(CAL_A * np.log(pb / (1 - pb)) + CAL_B)))
    d["md5"] = [hashlib.md5((RS / "images" / f).read_bytes()).hexdigest() for f in d.filename]
    salinan = d.duplicated("md5")
    # salinan harus punya probabilitas sama -> sekaligus memastikan urutan npz = urutan labels.csv
    g = d[d.duplicated("md5", keep=False)].groupby("md5")
    assert g.pa.nunique().max() == 1 and g.pb.nunique().max() == 1
    asli = {hashlib.md5(f.read_bytes()).hexdigest() for f in SMC.rglob("*.jpg")}
    sepuluh = ~d.md5.isin(asli)
    # 19 salinan = satu pasien utuh yang tercatat dua kali; 10 citra = satu pasien utuh
    assert salinan.sum() == 19 and d.patient_anon[salinan].nunique() == 1
    assert sepuluh.sum() == 10 and d.patient_anon[sepuluh].nunique() == 1

    hasil = {}
    for nama, m in (("lama_604", d.label >= 0), ("unik_585", ~salinan), ("bersih_575", ~salinan & ~sepuluh)):
        q = d[m]; y = q.label.to_numpy()
        kode, pas = pd.factorize(q.patient_anon); lp = q.groupby(kode).label.max().to_numpy()
        rng = np.random.default_rng(42); C = np.zeros((N, len(pas)))
        for c in (0, 1):
            i = np.where(lp == c)[0]
            C[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), N)
        W = C[:, kode]
        r = {"citra": len(q), "citra_ich": int(y.sum()), "pasien": len(pas), "pasien_ich": int(lp.sum())}
        ik = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
        auc = {}
        for k, kol in (("A", "pa"), ("B", "pb")):
            p = q[kol].to_numpy(); auc[k] = auc_bobot(y, p, W); t = roc_auc_score(y, p)
            assert abs(auc_bobot(y, p, np.ones((1, len(y))))[0] - t) < 1e-9
            r[f"auc_{k}"] = [float(t), *ik(auc[k])]
        r["auc_B_minus_A"] = [r["auc_B"][0] - r["auc_A"][0], *ik(auc["B"] - auc["A"])]
        for k, pos in (("A_0.5", q.pa >= .5), ("B_0.5_mentah", q.pb >= .5), ("B_0.3107_sistem", q.pb_kal >= THR_B)):
            pos = pos.to_numpy()
            for s, kl, ben in (("sens", 1, pos), ("spes", 0, ~pos)):
                w = W * (y == kl); r[f"{s}_{k}"] = [float(ben[y == kl].mean()), *ik((w * ben).sum(1) / w.sum(1))]
        hasil[nama] = r
        print(f"\n{nama}: {r['citra']} citra ({r['citra_ich']} perdarahan), {r['pasien']} pasien ({r['pasien_ich']} perdarahan)")
        for k, v in r.items():
            if isinstance(v, list): print(f"  {k:22s} {v[0]:.4f}  ({v[1]:.4f} s.d. {v[2]:.4f})")
    old = json.load(open("results/ablation/stats_rs.json"))
    assert abs(old["auc_a"] - hasil["lama_604"]["auc_A"][0]) < 1e-9 and abs(old["auc_b"] - hasil["lama_604"]["auc_B"][0]) < 1e-9
    out = Path("results/smc_bersih"); out.mkdir(parents=True, exist_ok=True)
    (out / "smc_bersih.json").write_text(json.dumps(
        {"bootstrap": f"per pasien, terstratifikasi, {N} ulangan, seed 42", "hasil": hasil}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
