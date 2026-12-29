r"""
uji_gate_semua_mode.py - Citra yang sama harus mendapat nilai mutu, jalur, dan keputusan yang sama di
mode Tunggal (/assess lalu /detect), Bulk (/detect_batch), dan Per Pasien (/detect_patient).

Irisan VALIDASI RSNA berukuran asli 512x512 (PNG dari DICOM, brain window); bukan data uji. Backend harus berjalan.
  py src/uji_gate_semua_mode.py http://127.0.0.1:8052 50     -> 25 ditandai gate + 25 tidak; Grad-CAM dan citra tampilan ikut dicek
  py src/uji_gate_semua_mode.py http://127.0.0.1:8052 500    -> 500 citra acak
"""
import base64
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import requests

import build_subset
from patient_eval import baca_zip, dari_bytes

# dicom_to_uint8 biasanya langsung mengecilkan ke 384; di sini ukuran asli dipertahankan
build_subset.cv2 = SimpleNamespace(resize=lambda x, *a, **k: x, INTER_AREA=cv2.INTER_AREA)
URL, N = sys.argv[1], int(sys.argv[2]); OUT = Path(f"results/uji_lanjutan/gate_semua_mode_{N}{'_online' if URL.startswith('https') else ''}.json")
kecil = lambda x: cv2.resize(x, (384, 384), interpolation=cv2.INTER_AREA)
lap = lambda x: float(cv2.Laplacian(x, cv2.CV_64F).var())
buka = lambda s: cv2.imdecode(np.frombuffer(base64.b64decode(s.split(",")[1]), np.uint8), 0)

d = pd.read_csv("data/processed_384/metadata.csv"); d = d[d.split == "val"]
if N == 50:
    d = d.merge(pd.read_csv("results/quality_census/rsna_40k/rsna_40k_per_image.csv")[["filename", "contrast", "sharpness"]], on="filename")
    low = (d.contrast < 72.2) | (d.sharpness < 255); d = pd.concat([d[m].sample(25, random_state=42) for m in (low, ~low)])
else:
    d = d.sample(N, random_state=7)
raw = {i: dari_bytes(b) for i, b in baca_zip([Path(f).stem for f in d.filename])}; X = [raw[Path(f).stem] for f in d.filename]
assert {x.shape for x in X} == {(512, 512)}
assert all((kecil(x) == cv2.imread("data/processed_384/images/" + f, 0)).all() for x, f in zip(X, d.filename))   # sama dengan dataset evaluasi
P = [cv2.imencode(".png", x)[1].tobytes() for x in X]; y = d.label.to_numpy() == 1


def kirim(jalur, f, **k):
    r = requests.post(URL + jalur, files=f, data=k, timeout=300); r.raise_for_status(); return r.json()


def banyak(jalur):
    R = []
    for i in range(0, N, 50):
        r = kirim(jalur, [("images", (f"irisan_{j}.png", p, "image/png")) for j, p in enumerate(P[i:i + 50])])
        if jalur == "/detect_patient":                           # irisan yang isinya persis sama dihitung sekali oleh mode ini
            q = {v["index"]: v for v in r["results"]}; q.update({v["index"]: q[v["sama_dengan_index"]] for v in r["duplicates"]}); R += [q[j] for j in range(50)]
        else: R += r["results"]
    return R


with ThreadPoolExecutor(3) as ex:
    T = list(ex.map(lambda p: kirim("/assess", {"image": ("a.png", p)}), P))
    D = list(ex.map(lambda v: kirim("/detect", {"image": ("a.png", v[0])}, apply_clahe=str(v[1]["recommend_clahe"]).lower()), zip(P, T)))
B, S = banyak("/detect_batch"), banyak("/detect_patient"); kol = lambda R, k: np.array([r[k] for r in R]); beda = lambda a, b: int((a != b).sum())
jalur, lama = kol(T, "recommend_clahe"), np.array([x.std() < 72.2 or lap(x) < 255 for x in X])
H = {"citra": N, "ukuran": "512x512", "lewat_clahe": int(jalur.sum()),
     "beda_dari_per_pasien": {m: {"kontras": beda(kol(Q, "contrast"), kol(S, "contrast")), "ketajaman": beda(kol(Q, "blur"), kol(S, "blur")), "jalur": beda(kol(R, "clahe_applied"), kol(S, "clahe_applied")),
                                  "keputusan": beda(kol(R, "hasICH"), kol(S, "hasICH")), "selisih_probabilitas_maks": round(float(np.abs(kol(R, "probability") - kol(S, "probability")).max()), 4)} for m, Q, R in (("tunggal", T, D), ("bulk", B, B))},
     "jalur_gate_lama_beda": beda(lama, jalur), "citra_tampil_beda_dari_citra_model": int(sum(not (buka(t["image_384"]) == kecil(x)).all() for t, x in zip(T, X))),
     "hasil": {m: dict(zip(("TP", "TN", "FP", "FN"), (int((q & y).sum()), int((~q & ~y).sum()), int((q & ~y).sum()), int((~q & y).sum())))) for m, q in (("tunggal", kol(D, "hasICH")), ("bulk", kol(B, "hasICH")), ("per_pasien", kol(S, "hasICH")))}}
if N == 50:
    G = [kirim("/detect_gradcam", {"image": ("a.png", p)}, apply_clahe=str(bool(c)).lower()) for p, c in zip(P, jalur)]
    GP = [kirim("/detect_gradcam", {"image": ("a.png", p)}, apply_clahe=str(bool(c)).lower(), per_pasien="true") for p, c in zip(P, jalur)]
    C = [kirim("/clahe", {"image": ("a.png", p)}) for p in P]; cl = cv2.createCLAHE(2.0, (8, 8))
    H["gradcam"] = {"tampil": sum("heatmap" in g for g in G), "keputusan_beda_dari_detect": beda(kol(G, "hasICH"), kol(D, "hasICH")), "selisih_probabilitas_maks": round(float(np.abs(kol(G, "probability") - kol(D, "probability")).max()), 4),
                    "peta_beda_dari_mode_per_pasien": sum(a["heatmap"] != b["heatmap"] for a, b in zip(G, GP)), "ukuran_peta": sorted({"x".join(map(str, buka(g["heatmap"]).shape)) for g in G})}
    H["citra_clahe_tampil_beda_dari_masukan_model_b"] = int(sum(not (buka(c["enhanced_image"]) == cl.apply(kecil(x))).all() for c, x in zip(C, X)))
    H["kontras_sebelum_clahe_beda_dari_gate"] = beda(kol(C, "contrast_before"), kol(T, "contrast"))
OUT.write_text(json.dumps(H, indent=1)); print(json.dumps(H))
