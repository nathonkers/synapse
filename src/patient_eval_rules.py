r"""
patient_eval_rules.py - Ambang gate dan aturan per pasien, HANYA data validasi.

Ambang kontras: kriteria sama dengan gate_operating_point.py (19 kandidat
kuantil; keuntungan AUC Model B terbesar di bawah ambang dengan batas bawah
IK 95% > 0), tetapi bootstrap mengambil ulang PASIEN karena slice dalam satu
pasien tidak saling bebas. Bila tak ada yang memenuhi, itu dilaporkan dan
keuntungan numerik terbesar dipakai sebagai cadangan, sama seperti skrip lama.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from manual_test_eval import wilson
from quality_gate import BLUR_THRESHOLD, CONTRAST_THRESHOLD

OUT = Path("results/patient_eval")
THR_A, THR_B = 0.5, 0.3107        # sama dengan deploy_model/app.py


def auc_bobot(y, p, W):
    """AUC berbobot; W berbentuk (n_boot, n)."""
    _, g = np.unique(p, return_inverse=True)
    o = np.argsort(g, kind="stable"); g = g[o]; y = y[o]; W = W[:, o]
    st = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    ps = np.add.reduceat(W * (y == 1), st, axis=1)
    ns = np.add.reduceat(W * (y == 0), st, axis=1)
    return (ps * (np.cumsum(ns, 1) - ns / 2)).sum(1) / (ps.sum(1) * ns.sum(1))


def gate(d, n_boot=1000):
    rng = np.random.default_rng(42)
    kode, _ = pd.factorize(d.pat)
    lp = d.groupby(kode).label.max().to_numpy()
    y = d.label.to_numpy(); pa = d.prob_a.to_numpy(); pb = d.prob_b.to_numpy()
    kon = d.kontras.to_numpy()
    CP = np.zeros((n_boot, len(lp)), np.float64)
    for b in range(n_boot):
        for c in (0, 1):
            i = np.where(lp == c)[0]
            CP[b] += np.bincount(rng.choice(i, len(i)), minlength=len(lp))
    satu = np.ones((1, len(d))); baris = []
    for T in np.quantile(kon, np.linspace(.05, .95, 19)):
        r = {"ambang": T}
        for nm, m in (("bawah", kon < T), ("atas", kon >= T)):
            f = lambda p, W: auc_bobot(y[m], p[m], W)
            r[f"n_{nm}"] = int(m.sum()); r[f"pos_{nm}"] = int(y[m].sum())
            r[f"auc_a_{nm}"] = f(pa, satu[:, m])[0]; r[f"auc_b_{nm}"] = f(pb, satu[:, m])[0]
            r[f"selisih_{nm}"] = r[f"auc_b_{nm}"] - r[f"auc_a_{nm}"]
            if nm == "bawah":
                D = np.concatenate([f(pb, W) - f(pa, W) for W in
                                    (CP[i:i + 100][:, kode[m]] for i in range(0, n_boot, 100))])
                r["ci_bawah"], r["ci_atas"] = np.nanpercentile(D, [2.5, 97.5])
        baris.append(r)
    s = pd.DataFrame(baris); s["persen_flag"] = 100 * s.n_bawah / len(d)
    sah = s[(s.selisih_bawah > 0) & (s.ci_bawah > 0)]
    b = (sah if len(sah) else s).selisih_bawah.idxmax()
    return s, float(s.ambang[b]), len(sah) > 0


def terpanjang(x):
    m = c = 0
    for v in x:
        c = c + 1 if v else 0; m = max(m, c)
    return m


def main():
    d = pd.read_csv(OUT / "val_prediksi_slice.csv").sort_values(["pat", "urutan"])
    assert set(d.split) == {"val"}
    sapu, T, signifikan = gate(d)
    sapu.to_csv(OUT / "val_gate_sapuan.csv", index=False)
    a, b = d.prob_a >= THR_A, d.prob_b >= THR_B
    lewat = lambda t: (d.kontras < t) | (d.blur < BLUR_THRESHOLD)
    sis = {"Model A": a, "Model B": b,
           "Sistem (ambang baru)": b.where(lewat(T), a),
           "Sistem (68,8 lama)": b.where(lewat(CONTRAST_THRESHOLD), a)}
    hasil, slc = [], []
    dp = pd.read_csv(OUT / "daftar_pasien.csv")
    y = dp[dp.split == "val"].set_index("pat").label
    assert set(y.index) == set(d.pat)
    for nm, h in sis.items():
        tp, fn = int((h & (d.label == 1)).sum()), int((~h & (d.label == 1)).sum())
        fp, tn = int((h & (d.label == 0)).sum()), int((~h & (d.label == 0)).sum())
        slc.append((nm, tp / (tp + fn), tn / (tn + fp), tp / (tp + fp)))
        g = h.groupby(d.pat)
        for at, n in (("jumlah", g.sum()), ("berurutan", g.apply(terpanjang))):
            for k in range(1, 6):
                p = n.reindex(y.index) >= k
                TP, FN = int((p & (y == 1)).sum()), int((~p & (y == 1)).sum())
                FP, TN = int((p & (y == 0)).sum()), int((~p & (y == 0)).sum())
                s, c = wilson(TP, TP + FN), wilson(TN, TN + FP)
                hasil.append(dict(model=nm, aturan=at, k=k, sens=TP / (TP + FN),
                                  sens_lo=s[0], sens_hi=s[1], spes=TN / (TN + FP),
                                  spes_lo=c[0], spes_hi=c[1],
                                  ppv=TP / (TP + FP) if TP + FP else np.nan,
                                  FN=FN, FP=FP, TP=TP, TN=TN))
    r = pd.DataFrame(hasil); r.to_csv(OUT / "val_aturan_pasien.csv", index=False)
    json.dump(dict(ambang_kontras_baru=T, signifikan=signifikan,
                   persen_slice_ke_B_baru=float(100 * lewat(T).mean()),
                   persen_slice_ke_B_lama=float(100 * lewat(CONTRAST_THRESHOLD).mean()),
                   persen_blur_di_bawah_255=float(100 * (d.blur < BLUR_THRESHOLD).mean())),
              open(OUT / "val_gate.json", "w"), indent=2)
    pd.set_option("display.width", 220, "display.max_rows", 99, "display.max_columns", 30)
    print("AUC slice semua A/B", auc_bobot(d.label.values, d.prob_a.values, np.ones((1, len(d)))),
          auc_bobot(d.label.values, d.prob_b.values, np.ones((1, len(d)))))
    print(open(OUT / "val_gate.json").read()); print(sapu.round(4).to_string())
    print("per slice (sens, spes, ppv)", *slc, sep="\n")
    print(r.round(3).to_string())
    print("slice positif/pasien positif", d[d.label == 1].groupby("pat").size().describe().to_dict())


if __name__ == "__main__":
    main()
