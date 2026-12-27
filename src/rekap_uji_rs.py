r"""
rekap_uji_rs.py - Rekap uji manual Set 1 dan Set 2, serta uji 1.403 citra perdarahan ICHRSISM.

  py src/rekap_uji_rs.py infer set1|set2|ich       -> logit A/B per citra (berkas LOKAL, tidak masuk git)
  py src/rekap_uji_rs.py rekap --xlsx1 "2 Manual Testing Synapse.xlsx" --xlsx2 "Manual Testing Synapse.xlsx"

Praproses, kalibrasi, dan ambang diambil langsung dari deploy_model/app.py; tidak ada pelatihan
atau perubahan ambang. IK 95%: bootstrap per PASIEN 10.000 ulangan, seed 42.
Keluaran yang masuk git (results/manual_test/rekap/) tidak memuat nama, kode, atau ID pasien.
"""
import argparse
import csv
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parent.parent
OUT = AKAR / "results/manual_test/rekap"
DIR = {"set1": AKAR / "data/external_rsna/images_numbered", "set2": Path("F:/RS_TEST/images_deid"),
       "ich": Path("F:/ICH_RSISM")}
POLA = {"set1": r"\d{4}_(ich|normal)\.png$", "set2": r"rs_\d{5}\.jpg$", "ich": r"\d{4}_ich\.jpg$"}


def infer(nama):
    os.chdir(AKAR / "deploy_model"); sys.path.insert(0, os.getcwd())
    import torch
    from PIL import Image
    import app as w
    ks = sorted(f for f in os.listdir(DIR[nama]) if re.match(POLA[nama], f))

    def baca(f):
        i = Image.open(DIR[nama] / f); i.load(); q = w.quality_assess(i)
        return w.preprocess(i), w.preprocess(w.apply_clahe_pil(i)), q["contrast"], q["blur"]
    A, B, Q = [], [], []
    with ThreadPoolExecutor(6) as ex, torch.no_grad():
        for i in range(0, len(ks), 64):
            b = list(ex.map(baca, ks[i:i + 64]))
            for L, m, j in ((A, w.model_a, 0), (B, w.model_b, 1)):
                L.append(m(torch.stack([x[j] for x in b]).to(w.DEVICE)).float().cpu().numpy().ravel())
            Q += [x[2:] for x in b]
    OUT.mkdir(parents=True, exist_ok=True)
    A, B, Q = np.concatenate(A), np.concatenate(B), np.array(Q)
    np.savez(OUT / f"{nama}_LOKAL.npz", f=[k.rsplit(".", 1)[0] for k in ks], pa=1 / (1 + np.exp(-A)),
             pb=1 / (1 + np.exp(-(w.CAL_A * B + w.CAL_B))), kontras=Q[:, 0], blur=Q[:, 1],
             thr=[w.THRESHOLD_A, w.THRESHOLD_B], gate=[w.CONTRAST_THRESHOLD, w.BLUR_THRESHOLD])
    print(nama, len(ks), "citra selesai")


def lembar(p):
    n = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"; z = zipfile.ZipFile(p)
    ss = ["".join(t.text or "" for t in s.iter(n + "t")) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
    baris = {}
    for c in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(n + "c"):
        v = c.find(n + "v")
        if v is not None and v.text:
            k, r = re.match(r"([A-Z]+)(\d+)", c.get("r")).groups()
            baris.setdefault(int(r), {})[k] = (ss[int(v.text)] if c.get("t") == "s" else v.text).strip()
    return {b["A"]: b for r, b in baris.items() if r > 1 and "A" in b}


def ik_pasien(ben, y, pasien, N=10000):
    """Sensitivitas/spesifisitas/akurasi dengan IK bootstrap per pasien (strata: pasien punya irisan positif)."""
    ben, y = np.asarray(ben, bool), np.asarray(y, bool)
    u, k = np.unique(np.asarray(pasien), return_inverse=True)
    t = {n: np.bincount(k, weights=m, minlength=len(u)) for n, m in
         (("sens", y), ("spes", ~y), ("akurasi", np.ones(len(y))))}
    h = {n: np.bincount(k, weights=ben & m, minlength=len(u)) for n, m in
         (("sens", y), ("spes", ~y), ("akurasi", np.ones(len(y), bool)))}
    rng = np.random.default_rng(42); C = np.zeros((N, len(u)))
    for s in (t["sens"] > 0, t["sens"] == 0):
        i = np.where(s)[0]
        if len(i): C[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), N)
    out = {}
    for n in t:
        if t[n].sum() == 0: continue
        with np.errstate(invalid="ignore"): v = (C @ h[n]) / (C @ t[n])
        out[n] = {"benar": int(h[n].sum()), "n": int(t[n].sum()), "nilai": float(h[n].sum() / t[n].sum()),
                  "ik95": [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]}
    return out


def pasien_set1():
    import pydicom
    r = Path("F:/rsna_data/rsna-intracranial-hemorrhage-detection/stage_2_train")
    L = {x["new_filename"][:-4]: re.search(r"ID_\w+", x["original_filename"])[0].removesuffix(".png")
         for x in csv.DictReader(open(AKAR / "data/external_rsna/images_numbered_labels.csv"))}
    with ThreadPoolExecutor(12) as ex:
        return dict(zip(L, ex.map(lambda i: str(pydicom.dcmread(r / f"{i}.dcm", stop_before_pixels=True,
                                                                specific_tags=["PatientID"]).PatientID), L.values())))


def rekap(a):
    H = {}
    muat = lambda n: dict(np.load(OUT / f"{n}_LOKAL.npz"))
    man = {f"rs_{r['new_filename'][:5]}": r["patient"] for r in csv.DictReader(open("F:/RS_TEST/manifest_rs.csv", encoding="utf-8-sig"))}
    for n, x, peta in (("set1", a.xlsx1, pasien_set1()), ("set2", a.xlsx2, man)):
        d, T = muat(n), lembar(x); f = [str(q) for q in d["f"]]; assert set(f) == set(T)
        b = np.array([T[q].get("B", "") for q in f]); c = np.array([T[q].get("C", "") for q in f]); s = np.array([T[q].get("D", "") for q in f])
        ada = b != ""; y = b == "Perdarahan"; p = np.array([peta[q] for q in f])
        # kolom prediksi hanya diisi bila ditandai/salah: Set 1 diisi saat SALAH, Set 2 diisi saat DITANDAI
        catat = np.where(c != "", ~y, y) if n == "set1" else c == "Perdarahan"
        A, B = d["pa"] >= d["thr"][0], d["pb"] >= d["thr"][1]
        rute = lambda t: np.where((d["kontras"] < t) | (d["blur"] < 255), B, A)
        r = {"citra": len(f), "tanpa_label": int((~ada).sum()), "perdarahan": int(y.sum()), "nonperdarahan": int((ada & ~y).sum()),
             "pasien": len(set(p[ada])), "pasien_perdarahan": len(set(p[y])), "ambang": {"A": float(d["thr"][0]), "B": float(d["thr"][1])}}
        r["kecocokan_catatan_dengan_model"] = {k: int((v == catat).sum()) for k, v in
            (("Model A", A), ("Model B", B), ("rute 81", rute(81)), ("rute 68,8", rute(68.8)), ("rute 72,2", rute(72.2)))}
        for k, v in (("catatan_spreadsheet", catat), ("Model A (dijalankan ulang)", A), ("Model B (dijalankan ulang)", B)):
            r[k] = ik_pasien((v == y)[ada], y[ada], p[ada])
        if n == "set2":
            kos = y & (c == ""); r["perdarahan_prediksi_kosong"] = {"jumlah": int(kos.sum()), "ditandai_salah": int((kos & (s == "0")).sum()),
                "ditandai_benar": int((kos & (s == "1")).sum()), "ditandai_salah_dan_ModelA_negatif": int((kos & (s == "0") & ~A).sum()),
                "ditandai_benar_dan_ModelA_negatif": int((kos & (s == "1") & ~A).sum()), "pasien": len(set(p[kos & (s == "0")]))}
            r["sensitivitas_menurut_kolom_benar_salah"] = [int((y & (s == "1")).sum()), int(y.sum())]
        H[n] = r
    d = muat("ich"); M = {r["new_filename"][:4] + "_ich": r["patient"] for r in csv.DictReader(open("F:/ICH_RSISM_manifest.csv", encoding="utf-8-sig"))}
    p = np.array([M[str(q)] for q in d["f"]]); y = np.ones(len(p), bool)
    A, B = d["pa"] >= d["thr"][0], d["pb"] >= d["thr"][1]; S = (d["kontras"] < d["gate"][0]) | (d["blur"] < d["gate"][1])
    H["ichrsism"] = {"citra": len(p), "pasien": len(set(p)), "irisan_per_pasien": [int(min(np.unique(p, return_counts=True)[1])), int(max(np.unique(p, return_counts=True)[1]))],
                     "persen_lewat_gate_ke_B": float(100 * S.mean()),
                     **{k: ik_pasien(v, y, p)["sens"] for k, v in (("Model A", A), ("Model B", B), ("Sistem (gate web)", np.where(S, B, A)))}}
    H["smc_585"] = json.load(open(AKAR / "results/smc_bersih/smc_bersih.json"))["hasil"]["unik_585"]
    (OUT / "rekap_uji_rs.json").write_text(json.dumps(H, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in H.items() if k != "smc_585"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("aksi", choices=["infer", "rekap"]); ap.add_argument("set", nargs="?", choices=list(DIR))
    ap.add_argument("--xlsx1"); ap.add_argument("--xlsx2"); a = ap.parse_args()
    infer(a.set) if a.aksi == "infer" else rekap(a)
