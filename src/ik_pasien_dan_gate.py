r"""
ik_pasien_dan_gate.py - Hitung ulang tanpa melatih model dan tanpa mengubah ambang.

  py src/ik_pasien_dan_gate.py he6000   -> SATU KALI: Model HE (citra di-HE) pada 6.000 irisan uji
  py src/ik_pasien_dan_gate.py ik       -> IK 95% bootstrap per PASIEN (2.000x, seed 42) dari prediksi tersimpan
  py src/ik_pasien_dan_gate.py gate     -> persen irisan yang ditandai gate setelah praproses 384x384

1.319 pasien uji per pasien tidak dipakai. Keluaran hanya angka gabungan.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import pasien_baru_dan_persen as U
from patient_eval_rules import auc_bobot

U.N = 2000                                                                # jumlah ulangan bootstrap
OUT, HE6 = Path("results/uji_lanjutan"), Path("results/model_he/prob_uji_6000.npz")
THR = {"Model A": 0.5, "Model B": 0.3107, "Model HE": 0.4707}


def tes():
    m = pd.read_csv("data/processed_384/metadata.csv"); return m[m.split == "test"].reset_index(drop=True)


def he6000():
    import model_he as M
    assert not HE6.exists(), "sudah pernah dijalankan; satu kali saja"
    K = json.load(open(M.KAL)); d = tes()
    p = M.sigmoid(K["cal_a"] * M.logit("he", [cv2.imread(str(M.IMG / f), 0) for f in d.filename]) + K["cal_b"])
    np.savez(HE6, y=d.label.to_numpy(), p_he=p); print("tersimpan", len(p))


def hitung(y, pat, P):
    kode, pas = pd.factorize(np.asarray(pat, dtype=object)); lp = pd.Series(y).groupby(kode).max().to_numpy(); W = U.bobot(lp)[:, kode]
    r, S = {"irisan": len(y), "perdarahan": int(y.sum()), "pasien": len(pas)}, {}
    for k, p in P.items():
        pos = p >= THR[k]; auc = auc_bobot(y, p, W); S[k] = {"auc": (roc_auc_score(y, p), auc)}
        for n, kl, ben in (("sensitivity", 1, pos), ("specificity", 0, ~pos)):
            w = W * (y == kl); S[k][n] = (ben[y == kl].mean(), (w * ben).sum(1) / w.sum(1))
        r[k] = {"ambang": THR[k], "TP": int((pos & (y == 1)).sum()), "TN": int((~pos & (y == 0)).sum()), "FP": int((pos & (y == 0)).sum()), "FN": int((~pos & (y == 1)).sum()),
                **{n: [float(v), *U.ik(b)] for n, (v, b) in S[k].items()}}
    for a, b in (("Model B", "Model A"), ("Model B", "Model HE"), ("Model HE", "Model A")):
        r[f"{a} - {b}"] = {n: [float(S[a][n][0] - S[b][n][0]), *U.ik(S[a][n][1] - S[b][n][1])] for n in S[a]}
    return r


def ik():
    s = pd.read_csv("results/patient_census/rsna_40k/rsna_40k_slice_patient.csv"); peta = dict(zip(s.filename, s.patient))
    L, h = np.load("results/stage2_kondisi/rsna_test_lokal/rsna_test_lokal_probs.npz", allow_pickle=True), np.load("results/model_he/prob_uji.npz")
    assert (h["y"] == L["y"]).all()
    H = {"ik": "bootstrap per pasien 2.000x, terstratifikasi label pasien, seed 42; ambang tetap",
         "terdegradasi_2131": hitung(L["y"].astype(int), [peta[n] for n in L["names"]], {"Model A": L["p_degradasi"], "Model B": L["p_clahe"], "Model HE": h["p_he"]})}
    d = tes(); a, b = (np.load(f"results/ablation/{k}_rsna_probs.npz") for k in "AB"); h = np.load(HE6); y = d.label.to_numpy()
    assert all((z["y"] == y).all() for z in (a, b, h))
    q = np.clip(b["p"].astype(float), 1e-12, 1 - 1e-7); q = 1 / (1 + np.exp(-(U.CAL_A * np.log(q / (1 - q)) + U.CAL_B)))
    H["uji_6000"] = hitung(y, [peta[n] for n in d.filename], {"Model A": a["p"], "Model B": q, "Model HE": h["p_he"]})
    H["uji_6000"]["catatan"] = "tiap model memakai jalurnya sendiri pada SEMUA citra: A citra asli, B citra di-CLAHE, HE citra di-HE; tanpa gate"
    (OUT / "ik_per_pasien.json").write_text(json.dumps(H, indent=1), encoding="utf-8"); print(json.dumps(H, indent=1))


def gate():
    from rsism_pasien import baca
    from smc_pasien import kembar
    ukur = lambda g: (float(g.std()), float(cv2.Laplacian(g, cv2.CV_64F).var()))

    def ringkas(k, b, ket):
        k, b = np.asarray(k, float), np.asarray(b, float); a, c = k < 72.2, b < 255; n = len(k); f = lambda v: [int(v.sum()), round(100 * float(v.mean()), 2)]
        return {"irisan": n, "kontras_rendah": f(a), "ketajaman_rendah": f(c), "keduanya": f(a & c), "total_ditandai": f(a | c), "ket": ket}
    H = {"gate": "kontras < 72,2 ATAU ketajaman < 255, diukur pada citra 384x384", "format": "[jumlah, persen]"}
    r = pd.read_csv("results/quality_census/rsna_40k/rsna_40k_per_image.csv"); sp = dict(pd.read_csv("data/processed_384/metadata.csv")[["filename", "split"]].values)
    H["RSNA_40000"] = ringkas(r.contrast, r.sharpness, "seluruh subset penelitian (latih, validasi, uji)")
    t = r[r.filename.map(sp) == "test"]; H["RSNA_uji_6000"] = ringkas(t.contrast, t.sharpness, "bagian uji per irisan")
    D = Path("F:/CT SCAN ONLY/DATASET_RS"); d = pd.read_csv(D / "labels.csv", encoding="utf-8-sig")
    import hashlib
    d["md5"] = [hashlib.md5((D / "images" / f).read_bytes()).hexdigest() for f in d.filename]; d = d.drop_duplicates("md5")
    H["SMC_berlabel_585"] = ringkas(*zip(*[ukur(baca(D / "images" / f)) for f in d.filename]), "citra berlabel tanpa 19 duplikat")
    m = pd.read_csv("results/smc_pasien/peta_kode_RAHASIA.csv"); q = pd.read_csv("results/smc_pasien/prediksi_LOKAL.csv"); q = q[~q.kode.isin(kembar(m)[0])]
    H["SMC_43_seri"] = ringkas(q.kontras, q.blur, "semua irisan 43 seri utuh")
    # Set 2: gate di rekap lama diukur pada ukuran asli, jadi diukur ulang pada 384. Citranya sudah tanpa teks.
    kecil = lambda f: ukur(cv2.resize(cv2.imdecode(np.fromfile(f, np.uint8), 0), (384, 384), interpolation=cv2.INTER_AREA))
    with ThreadPoolExecutor(8) as e: v = list(e.map(kecil, sorted(Path("F:/RS_TEST/images_deid").glob("rs_*.jpg"))))
    H["RSISM_set2_3000"] = ringkas(*zip(*v), "Set 2, uji manual")
    # Seri aksial otak RSISM: hanya kolom mutu yang dibaca; prediksi pasien lain tetap tidak dibuka.
    q = pd.concat([pd.read_csv(f"results/rsism_pasien/prediksi_{g}_LOKAL.csv", usecols=["kode", "kontras", "blur"]) for g in ("ich", "lain")])
    H["RSISM_seri_otak"] = ringkas(q.kontras, q.blur, f"semua irisan seri 2 (aksial otak) dari {q.kode.nunique()} pasien dengan seri utuh")
    (OUT / "gate_384.json").write_text(json.dumps(H, indent=1), encoding="utf-8"); print(json.dumps(H, indent=1))


if __name__ == "__main__":
    {"he6000": he6000, "ik": ik, "gate": gate}[sys.argv[1]]()
