r"""
patient_eval_cv.py - Skor per pasien dengan 5-fold CV per pasien (HANYA validasi).

Pada tiap lipatan, dari 4 lipatan latih saja: (1) kalibrasi Platt Model A dan B,
(2) ambang = ambang tertinggi dengan sensitivitas >= 90% (spesifisitas maksimum).
Lalu diterapkan pada lipatan yang tidak dilihat.
'>=k slice dengan ambang t' identik dengan 'probabilitas terbesar ke-k >= t'.
'Jelas lebih baik' = sens OOF >= 90% DAN batas bawah IK 95% selisih
spesifisitas terhadap aturan >=3 slice > 0 (bootstrap berpasangan per pasien).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from manual_test_eval import wilson
from quality_gate import BLUR_THRESHOLD

OUT = Path("results/patient_eval")
GATE = json.load(open(OUT / "val_gate.json"))["ambang_kontras_baru"]   # 72,2
SENS = 0.90
SKOR = [f"rerata top-{k}" for k in (1, 2, 3, 5)] + [f">={k} slice" for k in range(1, 6)]
MODEL = ["Sistem", "Model A", "Model B"]

d = pd.read_csv(OUT / "val_prediksi_slice.csv").sort_values(["pat", "urutan"])
assert set(d.split) == {"val"}
dp = pd.read_csv(OUT / "daftar_pasien.csv")
Y = dp[dp.split == "val"].set_index("pat").label.sort_index()
kode = Y.index.get_indexer(d.pat); y = Y.to_numpy(); n = len(y)
ys = d.label.to_numpy(); LA, LB = d.logit_a.to_numpy(), d.logit_b.to_numpy()
keB = ((d.kontras < GATE) | (d.blur < BLUR_THRESHOLD)).to_numpy()
awal = np.r_[0, np.flatnonzero(np.diff(kode)) + 1]


def platt(x, t):
    m = LogisticRegression(C=1e6).fit(x[:, None], t)
    return m.coef_[0, 0], m.intercept_[0]


def skor(p):
    """9 skor per pasien dari probabilitas slice."""
    o = np.lexsort((-p, kode)); q = p[o]
    top = np.stack([q[awal + j] for j in range(5)], 1)
    return np.column_stack([top[:, :k].mean(1) for k in (1, 2, 3, 5)] + [top])


def ambang(s, t):
    v = np.sort(s[t == 1])[::-1]
    return v[int(np.ceil(SENS * len(v) - 1e-9)) - 1]


def probs(cal):
    a, b = (1 / (1 + np.exp(-(c[0] * x + c[1]))) for c, x in zip(cal, (LA, LB)))
    return {"Sistem": np.where(keB, b, a), "Model A": a, "Model B": b}


def cv(seed):
    S = {m: np.zeros((n, 9)) for m in MODEL}; H = {m: np.zeros((n, 9), bool) for m in MODEL}
    N = {m: np.zeros(n, bool) for m in MODEL}; pilih = {m: [] for m in MODEL}; fold = np.zeros(n, int)
    for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y)):
        fold[te] = f; ms = np.isin(kode, tr)
        P = probs([platt(x[ms], ys[ms]) for x in (LA, LB)])
        for m in MODEL:
            s = skor(P[m]); T = np.array([ambang(s[tr, j], y[tr]) for j in range(9)])
            S[m][te] = s[te]; H[m][te] = s[te] >= T
            sp = [(s[tr, j][y[tr] == 0] < T[j]).mean() for j in range(9)]
            j = int(np.argmax(sp)); pilih[m].append(SKOR[j]); N[m][te] = s[te, j] >= T[j]
    return S, H, N, pilih, fold


def rekap(h):
    TP, FN = int((h & (y == 1)).sum()), int((~h & (y == 1)).sum())
    FP, TN = int((h & (y == 0)).sum()), int((~h & (y == 0)).sum())
    return dict(sens=TP / (TP + FN), sens_ik=wilson(TP, TP + FN), spes=TN / (TN + FP),
                spes_ik=wilson(TN, TN + FP), ppv=TP / (TP + FP), ppv_ik=wilson(TP, TP + FP),
                FN=FN, FP=FP)


rng = np.random.default_rng(42)
BS = [np.concatenate([rng.choice(np.where(y == c)[0], (y == c).sum()) for c in (0, 1)]) for _ in range(2000)]
ik = lambda f: tuple(np.percentile([f(i) for i in BS], [2.5, 97.5]))
auc = lambda s: (roc_auc_score(y, s), ik(lambda i: roc_auc_score(y[i], s[i])))

# aturan pembanding: >=3 slice pada ambang terpasang (0,5 / 0,3107)
a, b = (d.prob_a >= .5).to_numpy(), (d.prob_b >= .3107).to_numpy()
cnt = {m: np.bincount(kode, v, n) for m, v in {"Sistem": np.where(keB, b, a), "Model A": a, "Model B": b}.items()}

S, H, N, pilih, fold = cv(42)
baris = []
for m in MODEL:
    dasar = cnt[m] >= 3; A, I = auc(cnt[m])
    baris.append(dict(model=m, skor="PEMBANDING >=3 slice", auc=A, auc_ik=I, **rekap(dasar)))
    for j, nm in enumerate(SKOR + ["bersarang"]):
        h = N[m] if j == 9 else H[m][:, j]
        r = dict(model=m, skor=nm, **rekap(h))
        if j < 9:
            r["auc"], r["auc_ik"] = auc(S[m][:, j])
            r["auc_rerata_lipatan"] = np.mean([roc_auc_score(y[fold == f], S[m][fold == f, j]) for f in range(5)])
        for q, c in (("d_spes", 0), ("d_sens", 1)):
            v = (h == (y == 1)).astype(float) - (dasar == (y == 1))
            r[q] = v[y == c].mean(); r[q + "_ik"] = ik(lambda i: v[i][y[i] == c].mean())
        baris.append(r)
R = pd.DataFrame(baris); R.to_csv(OUT / "val_cv_skor.csv", index=False)

pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 99)
fm = lambda v: "-" if v is None or (np.isscalar(v) and v != v) else ("[" + "; ".join(f"{x:.3f}" for x in v) + "]" if isinstance(v, tuple) else f"{v:.3f}" if isinstance(v, float) else v)
print("gate", GATE, "| slice ke B %.1f%%" % (100 * keB.mean())); print(R.map(fm).to_string()); print("pilihan bersarang", pilih)

U = [cv(s) for s in range(20)]
print("\n20 pengacakan lipatan lain (Sistem): rerata sens, min, maks, rerata spes, min, maks, berapa kali sens>=90%")
for j, nm in enumerate(SKOR + ["bersarang"]):
    h = [u[2]["Sistem"] if j == 9 else u[1]["Sistem"][:, j] for u in U]
    e = np.array([k[y == 1].mean() for k in h]); c = np.array([(~k)[y == 0].mean() for k in h])
    print(f"{nm:<14}", *(f"{v:.3f}" for v in (e.mean(), e.min(), e.max(), c.mean(), c.min(), c.max())), int((e >= .9).sum()))

cal = [platt(x, ys) for x in (LA, LB)]; P = probs(cal)
fin = {m: dict(zip(SKOR, [float(ambang(skor(P[m])[:, j], y)) for j in range(9)])) for m in MODEL}
json.dump(dict(gate=GATE, platt_a=cal[0], platt_b=cal[1], ambang_seluruh_validasi=fin),
          open(OUT / "val_cv_parameter.json", "w"), indent=2)
print("Platt A", cal[0], "B", cal[1]); print(json.dumps(fin["Sistem"], indent=1))
for nm, p in (("A lama", d.prob_a), ("B lama", d.prob_b), ("A kal", P["Model A"]), ("B kal", P["Model B"])):
    print(nm, "rerata prob %.4f vs prevalensi slice %.4f" % (p.mean(), ys.mean()), "Brier %.4f" % ((p - ys) ** 2).mean())
