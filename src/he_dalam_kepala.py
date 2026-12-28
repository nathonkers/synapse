r"""
he_dalam_kepala.py - Analisis EKSPLORATIF: apakah kejatuhan Model HE disebabkan kabut pada latar hitam?

  py src/he_dalam_kepala.py masker     -> cek masker kepala saja, tanpa model dan tanpa label
  py src/he_dalam_kepala.py jalan      -> SATU KALI, setelah RENCANA_DALAM_KEPALA.json ter-commit

Hanya 1.000 citra VALIDASI (sama dengan DIAGNOSIS_VALIDASI.json). Tidak ada pelatihan, dan ambang tetap.
2.131 irisan uji dan 1.319 pasien uji tidak dibaca.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import model_he as M
from pasien_baru_dan_persen import bobot, ik
from patient_eval_rules import auc_bobot

OUT = Path("results/model_he"); RENCANA, HASIL = OUT / "RENCANA_DALAM_KEPALA.json", OUT / "hasil_dalam_kepala.json"
M.CKPT["reg"] = "checkpoints/hybrid_large_384_reg/hybrid_large_384_reg_best.pt"; M.OLAH["reg"] = lambda i: i
# nama: (model, Platt a, Platt b, ambang) - semuanya nilai yang sudah dikunci sebelumnya
MODEL = {"Tanpa peningkatan + Model A": ("reg", 1.0, 0.0, 0.5), "CLAHE + Model B": ("clahe", 0.464685, 1.825964, 0.3107),
         "HE + Model HE": ("he", 0.26825908195296194, 0.17169586838100648, 0.4707)}
ELIPS = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def kepala(img):
    """Masker kepala dari citra ASLI: piksel >10, opening 7x7 (memutus alas kepala), closing 25x25
    (menyatukan irisan wajah), komponen terbesar, lubang diisi."""
    b = cv2.morphologyEx((img > 10).astype(np.uint8), cv2.MORPH_OPEN, ELIPS(7))
    b = cv2.morphologyEx(cv2.copyMakeBorder(b, 30, 30, 30, 30, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, ELIPS(25))[30:-30, 30:-30].copy()
    n, L, st, _ = cv2.connectedComponentsWithStats(b)
    c, _ = cv2.findContours((L == 1 + int(st[1:, 4].argmax())).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    m = np.zeros_like(b); cv2.drawContours(m, c, -1, 1, -1)
    return m == 1


def data():
    d, X = M.baca("val")
    u = [i for i in d.sample(frac=1.0, random_state=42).index if M.is_good_reference(X[i], M.REFERENCE_BLUR_MIN, M.REFERENCE_CONTRAST_MIN)][:1000]
    d, O = d.loc[u].reset_index(drop=True), [X[i] for i in u]
    penuh = [M.degrade(x, "contrast_local", "sedang", seed=42 + k) for k, x in enumerate(O)]      # sama dengan pemeriksaan sebelumnya
    K = [kepala(x) for x in O]; dalam = [np.where(k, p, x) for k, p, x in zip(K, penuh, O)]
    assert all((q[~k] == x[~k]).all() and (q[k] == p[k]).all() for q, k, x, p in zip(dalam, K, O, penuh))
    return d, K, {"tanpa_degradasi": O, "degradasi_seluruh_citra": penuh, "degradasi_dalam_kepala": dalam}


def jalan():
    assert not HASIL.exists(), "sudah pernah dijalankan; satu kali saja"
    for p in (RENCANA, Path(__file__)):
        g = lambda *c: subprocess.run(["git", *c, str(p)], capture_output=True, text=True)
        assert g("ls-files", "--error-unmatch").returncode == 0 and not g("status", "--porcelain", "--").stdout, "commit dulu"
    d, _, C = data(); y = d.label.to_numpy()
    s = pd.read_csv("results/patient_census/rsna_40k/rsna_40k_slice_patient.csv"); pat = d.filename.map(dict(zip(s.filename, s.patient))); assert pat.notna().all()
    kode, pas = pd.factorize(pat); lp = d.groupby(kode).label.max().to_numpy(); W = bobot(lp)[:, kode]
    H = {"sifat": "eksploratif, data validasi", "irisan": len(y), "perdarahan": int(y.sum()), "pasien": len(pas), "ik": "bootstrap per pasien 10.000x terstratifikasi seed 42", "hasil": {}}
    P = {}
    for n, (j, a, b, t) in MODEL.items():
        z = M.logit(j, [x for X in C.values() for x in X]).reshape(len(C), -1)
        for c, zz in zip(C, z): P[c, n] = (M.sigmoid(a * zz + b), t)
    for c in C:
        r, A = H["hasil"].setdefault(c, {}), {}
        for n in MODEL:
            p, t = P[c, n]; pos = p >= t; A[n] = auc_bobot(y, p, W)
            e = r[n] = dict(ambang=t, TP=int((pos & (y == 1)).sum()), TN=int((~pos & (y == 0)).sum()), FP=int((pos & (y == 0)).sum()), FN=int((~pos & (y == 1)).sum()))
            for k, kl, ben in (("sensitivitas", 1, pos), ("spesifisitas", 0, ~pos)):
                w = W * (y == kl); e[k] = [float(ben[y == kl].mean()), *ik((w * ben).sum(1) / w.sum(1))]
            e["auc"] = [float(roc_auc_score(y, p)), *ik(A[n])]
        for n in ("HE + Model HE", "Tanpa peningkatan + Model A"):
            r[f"selisih AUC CLAHE - {n}"] = [r["CLAHE + Model B"]["auc"][0] - r[n]["auc"][0], *ik(A["CLAHE + Model B"] - A[n])]
    HASIL.write_text(json.dumps(H, indent=1), encoding="utf-8"); print(json.dumps(H, indent=1))


def masker(ke):
    _, K, C = data(); f = np.array([k.mean() for k in K])
    print("luas masker: min/median/maks", f.min().round(3), np.median(f).round(3), f.max().round(3), "| <15%:", int((f < .15).sum()), "| >70%:", int((f > .7).sum()))
    luar = np.array([(o[~k] > 10).mean() for o, k in zip(C["tanpa_degradasi"], K)]); print("piksel terang di luar masker: median", np.median(luar).round(4), "maks", luar.max().round(4))
    i = [*range(4), *np.argsort(f)[:2], *np.argsort(f)[-2:], *np.argsort(luar)[-2:]]; k = lambda a: cv2.resize(a, (180, 180))
    cv2.imwrite(ke, np.vstack([np.hstack([k(a) for q in b for a in (C["tanpa_degradasi"][q], K[q].astype(np.uint8) * 255, C["degradasi_dalam_kepala"][q])]) for b in np.reshape(i, (5, 2))]))


if __name__ == "__main__":
    masker(sys.argv[2]) if sys.argv[1] == "masker" else jalan()
