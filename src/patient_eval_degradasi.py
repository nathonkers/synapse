r"""
patient_eval_degradasi.py - Eksperimen kedua: ketahanan per pasien pada citra
TERDEGRADASI SINTETIS. Pasiennya sama dengan uji pertama (bukan pasien baru).
Rencana terkunci: results/patient_eval/RENCANA_DEGRADASI.json dan KUNCI.json.

  py src/patient_eval_degradasi.py extract --bagian val --cache X.npy
  py src/patient_eval_degradasi.py infer   --bagian val --cache X.npy
  py src/patient_eval_degradasi.py laporan --bagian val
"""
import argparse
import json
import subprocess
import zlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from degrade import DEGRADATION_GRADES, apply_clahe, degrade
from manual_test_eval import wilson
from patient_eval import OUT, baca_zip, dari_bytes

JENIS = "contrast_local"
MODEL = ["Sistem", "Model A", "Model B"]
TERKUNCI = ["src/patient_eval_degradasi.py", "src/patient_eval.py", "src/degrade.py",
            "results/patient_eval/KUNCI.json", "results/patient_eval/RENCANA_DEGRADASI.json",
            "results/patient_eval/daftar_pasien.csv"]


def keluaran(bagian):
    return OUT / f"{bagian}_degradasi_prediksi_slice.csv"


def jaga(bagian):
    """Data uji: semua berkas terkunci harus sudah di-commit, dan belum pernah dijalankan."""
    if bagian == "test":
        if (OUT / "DATA_UJI_DITUTUP.json").exists():
            raise SystemExit("Data uji sudah ditutup (DATA_UJI_DITUTUP.json).")
        subprocess.run(["git", "ls-files", "--error-unmatch", *TERKUNCI], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *TERKUNCI], check=True)
        if keluaran(bagian).exists():
            raise SystemExit("Eksperimen degradasi pada data uji sudah pernah dijalankan.")


def daftar(bagian):
    """Slice yang dipakai = slice uji pertama (DICOM rusak sudah dikeluarkan)."""
    s = pd.read_csv(OUT / f"{bagian}_prediksi_slice.csv")
    if bagian == "val":                      # cek bug saja: 50 positif + 50 negatif
        p = pd.read_csv(OUT / "daftar_pasien.csv")
        p = p[p.split == "val"].groupby("label").sample(50, random_state=42)
        s = s[s.pat.isin(p.pat)]
    return s.sort_values(["pat", "urutan"]).reset_index(drop=True)


def seed_pasien(pat):
    return zlib.crc32(pat.encode())


def extract(a):
    jaga(a.bagian)
    s = daftar(a.bagian); ix = {i: k for k, i in enumerate(s.id)}
    X = np.lib.format.open_memmap(a.cache, "w+", np.uint8, (len(s), 384, 384))
    for k, (i, r) in enumerate(baca_zip(s.id)):
        X[ix[i]] = dari_bytes(r)             # galat = berhenti, jangan diam-diam dilewati
        if k % 5000 == 4999: print(k + 1, flush=True)
    X.flush(); print("selesai", len(s))


def siapkan(arg):
    x, pat, tingkat = arg
    if tingkat != "asli":
        x = degrade(x, JENIS, tingkat, seed=seed_pasien(pat))
    return x, apply_clahe(x, 2.0, 8), float(x.std()), float(cv2.Laplacian(x, cv2.CV_64F).var())


def infer(a):
    import timm
    import torch
    jaga(a.bagian)
    app = {}
    for ln in open("deploy_model/app.py", encoding="utf-8"):
        for k in ("BACKBONE", "CAL_A", "CAL_B"):
            if ln.startswith(k + " "): app[k] = eval(ln.split("=", 1)[1].split("#")[0])
    M = torch.tensor((.485, .456, .406)).view(1, 3, 1, 1).cuda()
    S = torch.tensor((.229, .224, .225)).view(1, 3, 1, 1).cuda()

    def muat(p):
        m = timm.create_model(app["BACKBONE"], pretrained=False, num_classes=1, in_chans=3)
        m.load_state_dict(torch.load(p, map_location="cpu")); return m.cuda().eval()
    A, B = muat("deploy_model/synapse_model.pt"), muat("deploy_model/synapse_model_b.pt")

    @torch.no_grad()
    def lg(m, x):                            # batch 32 seperti uji pertama; batch lain menggeser logit
        x = torch.from_numpy(np.stack(x)).cuda().float().div(255)[:, None].expand(-1, 3, -1, -1)
        return m((x - M) / S).float().cpu().numpy().ravel()

    s = daftar(a.bagian); X = np.load(a.cache, mmap_mode="r"); assert len(X) == len(s)

    def jalan(tingkat, n):
        la, lb, kon, blur = [], [], [], []
        with ThreadPoolExecutor(12) as ex, ThreadPoolExecutor(1) as antre:
            siap = lambda k: list(ex.map(siapkan, [(np.array(X[i]), s.pat[i], tingkat) for i in range(k, min(k + 32, n))]))
            nanti = antre.submit(siap, 0)
            for k in range(0, n, 32):
                r = nanti.result()
                if k + 32 < n: nanti = antre.submit(siap, k + 32)
                la.append(lg(A, [q[0] for q in r])); lb.append(lg(B, [q[1] for q in r]))
                kon += [q[2] for q in r]; blur += [q[3] for q in r]
                if k // 32 % 200 == 0: print(tingkat, k, flush=True)
        return np.concatenate(la), np.concatenate(lb), np.array(kon), np.array(blur)

    # citra asli harus mereproduksi uji pertama; kalau tidak, berhenti sebelum degradasi
    n = min(640, len(s)); la, lb, kon, blur = jalan("asli", n)
    e = [float(np.abs(u - s[c][:n]).max()) for u, c in ((la, "logit_a"), (lb, "logit_b"), (kon, "kontras"), (blur, "blur"))]
    print("selisih maks vs uji pertama (logit A, logit B, kontras, ketajaman):", e, flush=True)
    assert e[0] < .05 and e[1] < .05 and e[2] < 1e-6 and e[3] < 1e-6
    sg = lambda v: 1 / (1 + np.exp(-v)); bagian = []
    for t in DEGRADATION_GRADES:
        la, lb, kon, blur = jalan(t, len(s))
        q = s[["pat", "urutan", "id", "label"]].copy(); q["tingkat"] = t
        q["prob_a"], q["prob_b"] = sg(la), sg(app["CAL_A"] * lb + app["CAL_B"])
        q["kontras"], q["blur"] = kon, blur; bagian.append(q)
    pd.concat(bagian).to_csv(keluaran(a.bagian), index=False); print("selesai", len(s), "slice x 3 tingkat")


def laporan(a):
    K = json.load(open(OUT / "KUNCI.json"))
    s = daftar(a.bagian); s["tingkat"] = "asli"
    d = pd.concat([s, pd.read_csv(keluaran(a.bagian))])
    d["gk"], d["gb"] = d.kontras < K["gate_kontras"], d.blur < K["gate_ketajaman"]
    d["clahe"] = d.gk | d.gb
    pa, pb = d.prob_a >= K["ambang_slice_a"], d.prob_b >= K["ambang_slice_b"]
    d["Model A"], d["Model B"], d["Sistem"] = pa, pb, pb.where(d.clahe, pa)
    dp = pd.read_csv(OUT / "daftar_pasien.csv").set_index("pat")
    pats = sorted(d.pat.unique()); y = dp.label.reindex(pats).to_numpy()
    if a.bagian == "test": assert set(pats) == set(dp.index[dp.split == "test"])
    rng = np.random.default_rng(42)
    BS = [np.concatenate([rng.choice(np.where(y == c)[0], (y == c).sum()) for c in (0, 1)]) for _ in range(2000)]
    F = {"sens": lambda h, c, t: h[t == 1].mean(), "spes": lambda h, c, t: 1 - h[t == 0].mean(),
         "ppv": lambda h, c, t: t[h].mean(), "auc": lambda h, c, t: roc_auc_score(t, c)}
    C, V, BV = {}, {}, {}
    for t, q in d.groupby("tingkat"):
        for m in MODEL:
            c = C[t, m] = q.groupby("pat")[m].sum().reindex(pats).to_numpy(); h = c >= K["min_slice_positif"]
            V[t, m] = {f: float(F[f](h, c, y)) for f in F}
            BV[t, m] = {f: np.array([F[f](h[i], c[i], y[i]) for i in BS]) for f in F}

    def selisih(u, v):
        return {f: [V[u][f] - V[v][f], *np.percentile(BV[u][f] - BV[v][f], [2.5, 97.5])] for f in F}
    asli_lolos = set(d.id[(d.tingkat == "asli") & ~d.clahe])
    out = dict(catatan="Citra SINTETIS; pasien SAMA dengan uji pertama.", bagian=a.bagian, pasien=len(pats),
               positif=int(y.sum()), slice=len(s), tingkat={})
    for t in ["asli", *DEGRADATION_GRADES]:
        q = d[d.tingkat == t]; assert len(q) == len(s); r = dict(hasil={})
        for m in MODEL:
            h = C[t, m] >= K["min_slice_positif"]
            TP, FN = int((h & (y == 1)).sum()), int((~h & (y == 1)).sum())
            FP, TN = int((h & (y == 0)).sum()), int((~h & (y == 0)).sum())
            r["hasil"][m] = dict(TP=TP, TN=TN, FP=FP, FN=FN, sens=[V[t, m]["sens"], *wilson(TP, TP + FN)],
                                 spes=[V[t, m]["spes"], *wilson(TN, TN + FP)], ppv=[V[t, m]["ppv"], *wilson(TP, TP + FP)],
                                 auc=[V[t, m]["auc"], *np.percentile(BV[t, m]["auc"], [2.5, 97.5])])
        r["sistem_minus"] = {m: selisih((t, "Sistem"), (t, m)) for m in MODEL[1:]}
        if t != "asli": r["terhadap_citra_asli"] = {m: selisih((t, m), ("asli", m)) for m in MODEL}
        L = q[q.id.isin(asli_lolos)]
        r["gate"] = dict(persen_dikenali=100 * q.clahe.mean(), karena_kontras=100 * q.gk.mean(),
                         karena_ketajaman=100 * q.gb.mean(), slice_lolos_saat_asli=len(L),
                         persen_dikenali_dari_yang_lolos_saat_asli=100 * L.clahe.mean())
        out["tingkat"][t] = r
    j = json.dumps(out, indent=1, default=float, ensure_ascii=False)
    (OUT / f"{a.bagian}_degradasi_laporan.json").write_text(j, encoding="utf-8")
    if a.bagian == "test":                   # prediksi per pasien, kode anonim sama dengan uji pertama
        kode = pd.read_csv(OUT / "test_peta_kode_RAHASIA.csv").set_index("pat").kode
        T = pd.concat([pd.DataFrame({"kode_pasien": kode.reindex(pats).values, "tingkat": t, "label": y,
             **{f"n_pos_{m.lower().replace(' ', '_')}": C[t, m] for m in MODEL},
             **{f"pred_{m.lower().replace(' ', '_')}": (C[t, m] >= K["min_slice_positif"]).astype(int) for m in MODEL}})
             for t in ["asli", *DEGRADATION_GRADES]])
        T.to_csv(OUT / "test_degradasi_anonim_pasien.csv", index=False)
    for t, r in out["tingkat"].items():
        print("\n==", t, "| gate", {k: round(v, 1) for k, v in r["gate"].items()})
        for m, v in r["hasil"].items():
            print(f"{m:8}", {k: v[k] for k in ("TP", "TN", "FP", "FN")}, {k: np.round(v[k], 3).tolist() for k in F})
        for nm in ("sistem_minus", "terhadap_citra_asli"):
            for m, v in r.get(nm, {}).items(): print(" ", nm, m, {k: np.round(x, 3).tolist() for k, x in v.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tahap", choices=["extract", "infer", "laporan"])
    ap.add_argument("--bagian", choices=["val", "test"], default="val"); ap.add_argument("--cache")
    a = ap.parse_args(); globals()[a.tahap](a)
