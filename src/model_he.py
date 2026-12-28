r"""
model_he.py - Kalibrasi dan uji Model HE, dengan cara yang sama seperti Model B.

  py src/model_he.py kalibrasi clahe   -> cek alat: harus menghasilkan lagi angka Model B
  py src/model_he.py kalibrasi he      -> Platt + ambang Youden di VALIDASI, ditulis ke KALIBRASI_HE.json
  py src/model_he.py uji clahe         -> cek alat: harus menghasilkan lagi hasil lama 2.131 irisan
  py src/model_he.py uji he            -> SATU KALI, setelah KALIBRASI_HE.json ter-commit

Citra uji = 2.131 irisan split test yang sama dengan results/stage2_kondisi/rsna_test_lokal
(contrast_local, sedang, seed 42). 1.319 pasien uji per pasien tidak dipakai.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from degrade import apply_clahe, apply_he, degrade
from eval_conditions import bootstrap_auc, is_good_reference, load_model, metrics_at, predict_logits, sigmoid
from model import get_normalization
from quality_gate import REFERENCE_BLUR_MIN, REFERENCE_CONTRAST_MIN

BB, IMG, OUT = "mnv4_hybrid_large", Path("data/processed_384/images"), Path("results/model_he")
LAMA = Path("results/stage2_kondisi/rsna_test_lokal/rsna_test_lokal_probs.npz")
CKPT = {k: f"checkpoints/hybrid_large_384_{k}/hybrid_large_384_{k}_best.pt" for k in ("clahe", "he")}
OLAH = {"clahe": lambda i: apply_clahe(i, 2.0, 8), "he": apply_he}
KAL = OUT / "KALIBRASI_HE.json"


def logit(j, X):
    mean, std, uk = get_normalization(BB)
    return predict_logits(load_model(CKPT[j], BB, "cuda"), [OLAH[j](x) for x in X], mean, std, uk, "cuda", 32, j).astype(float)


def baca(split):
    d = pd.read_csv("data/processed_384/metadata.csv"); d = d[d.split == split].reset_index(drop=True)
    return d, [cv2.imread(str(IMG / f), 0) for f in d.filename]


def kalibrasi(j):
    if j == "he" and KAL.exists(): raise SystemExit("KALIBRASI_HE.json sudah ada; tidak ditimpa")
    d, X = baca("val"); y = d.label.to_numpy(); z = logit(j, X)
    m = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(z[:, None], y)          # sama dengan calibrate_model_b.py
    a, b = float(m.coef_[0, 0]), float(m.intercept_[0]); p = sigmoid(a * z + b)
    f, t, h = roc_curve(y, p); r = {"cal_a": a, "cal_b": b, "ambang": round(float(h[int(np.argmax(t - f))]), 4), "n_validasi": len(y), "auc_validasi": float(roc_auc_score(y, z))}
    print(json.dumps(r))
    if j == "he": OUT.mkdir(exist_ok=True, parents=True); KAL.write_text(json.dumps(r, indent=1))


def uji(j):
    if j == "he":
        assert not (OUT / "hasil_uji.json").exists(), "sudah pernah dijalankan; satu kali saja"
        g = lambda *c: subprocess.run(["git", *c, KAL.as_posix()], capture_output=True, text=True)
        assert g("ls-files", "--error-unmatch").returncode == 0 and not g("status", "--porcelain", "--").stdout, "commit KALIBRASI_HE.json dulu"
        K = json.load(open(KAL))
    else: K = {"cal_a": 0.464685, "cal_b": 1.825964, "ambang": 0.3107}
    d, X = baca("test"); u = d.sample(frac=1.0, random_state=42).index                        # urutan sama dengan eval_conditions.py
    u = [i for i in u if is_good_reference(X[i], REFERENCE_BLUR_MIN, REFERENCE_CONTRAST_MIN)]
    L = np.load(LAMA, allow_pickle=True); assert list(L["names"]) == list(d.filename[u]) and len(u) == 2131
    y = L["y"]; p = sigmoid(K["cal_a"] * logit(j, [degrade(X[i], "contrast_local", "sedang", seed=42 + k) for k, i in enumerate(u)]) + K["cal_b"])
    if j == "clahe":
        print("selisih probabilitas maks vs hasil lama", float(np.abs(p - L["p_clahe"]).max()), "| keputusan beda", int(((p >= .3107) != (L["p_clahe"] >= .3107)).sum())); return
    P = {"tanpa_peningkatan_model_a": L["p_degradasi"], "clahe_model_b": L["p_clahe"], "he_model_he": p}
    T = {"tanpa_peningkatan_model_a": .5, "clahe_model_b": .3107, "he_model_he": K["ambang"]}
    ci, pas, _ = bootstrap_auc(y, P)
    H = {"n": len(y), "positif": int(y.sum()), "kalibrasi": K, "hasil": {k: {**metrics_at(y, P[k], T[k]), "auc_ik95": ci[k]} for k in P}, "selisih_auc": pas}
    (OUT / "hasil_uji.json").write_text(json.dumps(H, indent=1)); np.savez(OUT / "prob_uji.npz", y=y, p_he=p); print(json.dumps(H, indent=1))


if __name__ == "__main__":
    {"kalibrasi": kalibrasi, "uji": uji}[sys.argv[1]](sys.argv[2])
