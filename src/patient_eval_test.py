r"""
patient_eval_test.py - Laporan akhir per pasien dengan parameter KUNCI.json.
Tidak ada pemilihan aturan maupun ambang di sini.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from manual_test_eval import wilson
from patient_eval import OUT, RSNA

JENIS = ["epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
MODEL = ["Sistem", "Model A", "Model B"]


def main(bagian):
    K = json.load(open(OUT / "KUNCI.json"))
    d = pd.read_csv(OUT / f"{bagian}_prediksi_slice.csv").sort_values(["pat", "urutan"])
    assert set(d.split) == {bagian}
    dp = pd.read_csv(OUT / "daftar_pasien.csv"); dp = dp[dp.split == bagian].set_index("pat")
    assert set(dp.index) == set(d.pat)
    d["jalur_clahe"] = (d.kontras < K["gate_kontras"]) | (d.blur < K["gate_ketajaman"])
    a, b = d.prob_a >= K["ambang_slice_a"], d.prob_b >= K["ambang_slice_b"]
    d["pos_Model A"], d["pos_Model B"], d["pos_Sistem"] = a, b, b.where(d.jalur_clahe, a)
    g = d.groupby("pat")
    P = dp[["label", "n_slice", "n_slice_positif"]].copy()
    P["n_slice_clahe"] = g.jalur_clahe.sum()
    for m in MODEL:
        P[f"n_pos_{m}"] = g[f"pos_{m}"].sum(); P[f"pred_{m}"] = P[f"n_pos_{m}"] >= K["min_slice_positif"]
    y = P.label.to_numpy()
    rng = np.random.default_rng(42)
    BS = [np.concatenate([rng.choice(np.where(y == c)[0], (y == c).sum()) for c in (0, 1)]) for _ in range(2000)]
    ik = lambda f: [float(v) for v in np.percentile([f(i) for i in BS], [2.5, 97.5])]
    f1 = lambda h, t: 2 * (h & (t == 1)).sum() / (h.sum() + (t == 1).sum())
    hasil, H = {}, {}
    for m in MODEL:
        h = H[m] = P[f"pred_{m}"].to_numpy(); c = P[f"n_pos_{m}"].to_numpy()
        TP, FN = int((h & (y == 1)).sum()), int((~h & (y == 1)).sum())
        FP, TN = int((h & (y == 0)).sum()), int((~h & (y == 0)).sum())
        r = dict(TP=TP, TN=TN, FP=FP, FN=FN)
        for nm, k, n in (("sens", TP, TP + FN), ("spes", TN, TN + FP), ("ppv", TP, TP + FP), ("npv", TN, TN + FN)):
            r[nm] = [k / n, *wilson(k, n)]
        r["f1"] = [f1(h, y), *ik(lambda i: f1(h[i], y[i]))]
        r["auc"] = [roc_auc_score(y, c), *ik(lambda i: roc_auc_score(y[i], c[i]))]
        hasil[m] = r
    beda = {}
    for m in MODEL[1:]:
        s, o = H["Sistem"], H[m]; v = s.astype(float) - o
        beda[m] = dict(
            sens=[v[y == 1].mean(), *ik(lambda i: v[i][y[i] == 1].mean())],
            spes=[-v[y == 0].mean(), *ik(lambda i: -v[i][y[i] == 0].mean())],
            keputusan_beda=int((s != o).sum()),
            jadi_benar=int(((s != o) & (s == (y == 1))).sum()),
            jadi_salah=int(((s != o) & (s != (y == 1))).sum()),
            positif_jadi_terdeteksi=int((s & ~o & (y == 1)).sum()),
            positif_jadi_terlewat=int((~s & o & (y == 1)).sum()),
            normal_jadi_benar=int((~s & o & (y == 0)).sum()),
            normal_jadi_alarm=int((s & ~o & (y == 0)).sum()))
    clahe = dict(persen_slice=float(100 * d.jalur_clahe.mean()),
                 persen_karena_kontras=float(100 * (d.kontras < K["gate_kontras"]).mean()),
                 persen_karena_ketajaman=float(100 * (d.blur < K["gate_ketajaman"]).mean()),
                 pasien_dgn_min_1_slice_clahe=int((P.n_slice_clahe > 0).sum()))
    w = pd.read_csv(OUT / f"{bagian}_waktu_inferensi.csv")
    pra = json.load(open(OUT / f"{bagian}_waktu_praproses.json"))["ms_praproses_per_slice"]
    waktu = dict(n=len(w), median=w.detik.median(), p2_5=w.detik.quantile(.025), p97_5=w.detik.quantile(.975),
                 maks=w.detik.max(), praproses_dicom_ms_per_slice=pra)

    # jenis perdarahan pada seri terpilih (deskriptif)
    l = pd.read_csv(RSNA / "stage_2_train.csv").drop_duplicates("ID")
    l[["id", "jenis"]] = l.ID.str.rsplit("_", n=1, expand=True)
    l = l[l.id.isin(d.id[d.label == 1]) & (l.Label == 1)]
    l["pat"] = l.id.map(d.set_index("id").pat)
    for j in JENIS:
        P[j] = P.index.isin(l.pat[l.jenis == j]).astype(int)
    pos = P[P.label == 1]; lewat = pos[~pos.pred_Sistem]; kena = pos[pos.pred_Sistem]
    kel = pd.cut(pos.n_slice_positif, [0, 2, 5, 10, 99], labels=["1-2", "3-5", "6-10", ">10"])
    desk = dict(median_slice_terlewat=lewat.n_slice_positif.median(), median_slice_terdeteksi=kena.n_slice_positif.median(),
                per_jumlah_slice={k: [int((~v.pred_Sistem).sum()), len(v)] for k, v in pos.groupby(kel, observed=True)},
                per_jenis={j: [int((~pos.pred_Sistem & (pos[j] == 1)).sum()), int(pos[j].sum())] for j in JENIS},
                satu_jenis_saja={j: [int((~pos.pred_Sistem & (pos[j] == 1) & (pos[JENIS].sum(axis=1) == 1)).sum()),
                                     int(((pos[j] == 1) & (pos[JENIS].sum(axis=1) == 1)).sum())] for j in JENIS})

    # CSV berkode anonim
    kode = {p: f"P{i + 1:04d}" for i, p in enumerate(np.random.default_rng(42).permutation(sorted(P.index)))}
    pd.Series(kode, name="kode").rename_axis("pat").to_csv(OUT / f"{bagian}_peta_kode_RAHASIA.csv")
    P.index = P.index.map(kode); P = P.rename_axis("kode_pasien").sort_index()
    ganti = {f"{x}_{m}": f"{x}_{m.lower().replace(' ', '_')}" for x in ("n_pos", "pred", "pos") for m in MODEL}
    P.rename(columns=ganti).astype({ganti[f"pred_{m}"]: int for m in MODEL}).to_csv(OUT / f"{bagian}_anonim_pasien.csv")
    d["kode_pasien"] = d.pat.map(kode)
    q = d.rename(columns=ganti)[["kode_pasien", "urutan", "label", "kontras", "blur", "jalur_clahe", "prob_a", "prob_b",
                                 "pos_sistem", "pos_model_a", "pos_model_b"]].sort_values(["kode_pasien", "urutan"])
    q.astype({c: int for c in q if q[c].dtype == bool}).round(6).to_csv(OUT / f"{bagian}_anonim_slice.csv", index=False)

    out = dict(bagian=bagian, pasien=len(P), positif=int(y.sum()), slice=len(d),
               slice_gagal=len(pd.read_csv(OUT / f"{bagian}_gagal.csv")), hasil=hasil, selisih_sistem=beda,
               clahe=clahe, waktu=waktu, deskriptif=desk)
    s = json.dumps(out, indent=1, default=float, ensure_ascii=False)
    (OUT / f"{bagian}_laporan_akhir.json").write_text(s, encoding="utf-8"); print(s)
    print(P[(P.label == 1) & ~P.pred_Sistem][["n_slice", "n_slice_positif", "n_pos_Sistem", *JENIS]].to_string())


if __name__ == "__main__":
    main(sys.argv[1])
