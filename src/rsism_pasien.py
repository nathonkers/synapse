r"""
rsism_pasien.py - Uji per pasien pada seri 2 RSISM (JPG) dengan konfigurasi KUNCI.json.

  py src/rsism_pasien.py siapkan        -> daftar seri + kode acak (LOKAL), tanpa model
  py src/rsism_pasien.py geladi         -> cek bug pada citra RSNA, bukan RSISM
  py src/rsism_pasien.py jalan ich      -> SATU KALI: 39 pasien ICHRSISM (butuh rencana ter-commit)
  py src/rsism_pasien.py laporan        -> sensitivitas 39 pasien
  py src/rsism_pasien.py jalan lain     -> SATU KALI: pasien lain, HANYA menyimpan prediksi

Tidak pernah mencetak nama. Tidak ada ambang atau aturan yang dipilih di sini.
"""
import csv
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

AKAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AKAR / "src"))
from manual_test_eval import wilson
from prepare_ich_set import deidentify

OUT = AKAR / "results/rsism_pasien"
RENCANA = OUT / "RENCANA.json"
PETA = OUT / "peta_kode_RAHASIA.csv"
RSISM, ICH = Path("F:/RSISM"), Path("F:/ICHRSISM")
K = json.load(open(AKAR / "results/patient_eval/KUNCI.json"))
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()


def siapkan():
    assert not PETA.exists(), "peta sudah ada; tidak ditimpa"
    seri = {}
    for p in RSISM.iterdir():
        for s in p.glob("*/Series-*"):
            f = sorted(x.name for x in s.iterdir() if x.suffix.lower() == ".jpg")
            if f: seri.setdefault(p.name, {}).setdefault(s.name, []).append((s, f))
    # 39 pasien: nama folder sama; kalau beda penulisan, cocokkan lewat isi berkas yang identik
    ich, lewat_isi = set(), 0
    for p in ICH.iterdir():
        if p.name in seri: ich.add(p.name); continue
        mau = {x.name: md5(x) for x in p.iterdir()}
        kena = {q for q, v in seri.items() for L in v.values() for s, f in L
                if set(mau) <= set(f) and all(md5(s / n) == h for n, h in mau.items())}
        assert len(kena) == 1, "pasien tidak bisa dicocokkan"
        ich |= kena; lewat_isi += 1
    nama = sorted(seri); secrets.SystemRandom().shuffle(nama)          # kode acak, tidak bisa diturunkan ulang
    baris, st = [], {}
    for i, p in enumerate(nama, 1):
        L = seri[p].get("Series-002", []); g = "ich" if p in ich else "lain"
        no = sorted(int(re.search(r"-(\d+)\.jpg$", f)[1]) for f in L[0][1]) if len(L) == 1 else []
        status = ("tanpa seri 2" if not L else "lebih dari satu seri 2" if len(L) > 1 else
                  "nomor tidak lengkap" if no != list(range(1, len(no) + 1)) else
                  "kurang dari 20 irisan" if len(no) < 20 else "utuh")
        baris.append([f"RS{i:04d}", g, status, len(no), str(L[0][0]) if len(L) == 1 else "", p])
        st.setdefault(g, {}).setdefault(status, 0); st[g][status] += 1
    with open(PETA, "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h); w.writerow(["kode", "grup", "status", "n_irisan", "seri", "nama"]); w.writerows(baris)
    print(json.dumps({"pasien_dicocokkan_lewat_isi_berkas": lewat_isi, "status": st}, indent=1))


def daftar(grup):
    return [r for r in csv.DictReader(open(PETA, encoding="utf-8")) if r["grup"] == grup and r["status"] == "utuh"]


def baca(p):
    """De-ID (margin teks dihitamkan, sama seperti Set 2) -> abu-abu 384x384 INTER_AREA, sebelum gate."""
    g = np.array(Image.open(p).convert("L")); o = deidentify(g)[0]
    o = np.zeros_like(g) if o is None else o
    return cv2.resize(o, (384, 384), interpolation=cv2.INTER_AREA)


def muat_model():
    os.chdir(AKAR / "deploy_model"); sys.path.insert(0, os.getcwd())
    import app
    assert (app.THRESHOLD_A, app.THRESHOLD_B) == (K["ambang_slice_a"], K["ambang_slice_b"])
    assert (app.PASIEN_GATE_KONTRAS, app.PASIEN_GATE_KETAJAMAN, app.PASIEN_MIN_POSITIF) == (
        K["gate_kontras"], K["gate_ketajaman"], K["min_slice_positif"])
    return app


def prediksi(app, X):
    import torch
    M, S = (torch.tensor(v).view(1, 3, 1, 1).to(app.DEVICE) for v in (app.MEAN, app.STD))
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    @torch.no_grad()
    def lg(m, x):
        r = []
        for k in range(0, len(x), 32):
            t = torch.from_numpy(np.stack(x[k:k + 32])).to(app.DEVICE).float().div(255)[:, None].expand(-1, 3, -1, -1)
            r.append(m((t - M) / S).float().cpu().numpy().ravel())
        return np.concatenate(r)
    sg = lambda v: 1 / (1 + np.exp(-v))
    a = sg(lg(app.model_a, X)); b = sg(app.CAL_A * lg(app.model_b, [cl.apply(x) for x in X]) + app.CAL_B)
    return a, b, [float(x.std()) for x in X], [float(cv2.Laplacian(x, cv2.CV_64F).var()) for x in X]


def geladi():
    d = AKAR / "data/external_rsna/images_numbered"; f = sorted(d.iterdir())[1480:1520]
    app = muat_model(); X = [baca(p) for p in f]; a, b, kon, bl = prediksi(app, X)
    w = app.prediksi_pasien(X); s = (np.array(kon) < K["gate_kontras"]) | (np.array(bl) < K["gate_ketajaman"])
    assert [r["clahe_applied"] for r in w] == s.tolist()
    h = np.where(s, b >= K["ambang_slice_b"], a >= K["ambang_slice_a"]); p = np.where(s, b, a)
    print("citra RSNA", len(X), "| ke CLAHE", int(s.sum()), "| selisih probabilitas maks dengan web",
          round(float(max(abs(p - [r["probability"] for r in w]))), 4), "| keputusan irisan beda",
          int((h != [r["hasICH"] for r in w]).sum()))


def jalan(grup):
    keluar = OUT / f"prediksi_{grup}_LOKAL.csv"
    assert not keluar.exists(), "sudah pernah dijalankan; satu kali saja"
    for p in (RENCANA, Path(__file__)):
        g = lambda *c: subprocess.run(["git", *c, str(p)], cwd=AKAR, capture_output=True, text=True)
        assert g("ls-files", "--error-unmatch").returncode == 0 and not g("status", "--porcelain", "--").stdout, "commit dulu"
    L = daftar(grup); app = muat_model(); baris = []
    with ThreadPoolExecutor(8) as ex, ThreadPoolExecutor(1) as antre:
        siap = lambda r: list(ex.map(baca, sorted(Path(r["seri"]).glob("*.jpg"))))
        nanti = antre.submit(siap, L[0])
        for i, r in enumerate(L):
            X = nanti.result()
            if i + 1 < len(L): nanti = antre.submit(siap, L[i + 1])
            assert len(X) == int(r["n_irisan"])
            baris += [[r["kode"], j, *v] for j, v in enumerate(zip(*prediksi(app, X)), 1)]
    with open(keluar, "x", newline="") as h:
        w = csv.writer(h); w.writerow(["kode", "irisan", "prob_a", "prob_b", "kontras", "blur"]); w.writerows(baris)
    print(grup, "tersimpan:", len(L), "pasien,", len(baris), "irisan")          # sengaja tanpa hasil


def laporan():
    """Hanya 39 pasien ICHRSISM. Prediksi pasien lain tidak pernah dibaca di sini."""
    P = {}
    for r in csv.DictReader(open(OUT / "prediksi_ich_LOKAL.csv")):
        s = float(r["kontras"]) < K["gate_kontras"] or float(r["blur"]) < K["gate_ketajaman"]
        a, b = float(r["prob_a"]) >= K["ambang_slice_a"], float(r["prob_b"]) >= K["ambang_slice_b"]
        P.setdefault(r["kode"], []).append((b if s else a, a, b, s))
    n = np.array([len(v) for v in P.values()]); C = np.array([np.sum(v, 0) for v in P.values()])
    H = {"citra": "JPG 8-bit hasil ekspor, seri 2, de-ID", "pasien": len(P), "irisan": int(n.sum()),
         "irisan_per_seri": {"min": int(n.min()), "median": float(np.median(n)), "maks": int(n.max()),
                             "di_luar_24_55": int(((n < 24) | (n > 55)).sum())},
         "persen_irisan_lewat_clahe": float(100 * C[:, 3].sum() / n.sum()), "hasil": {}}
    for j, m in enumerate(("Sistem", "Model A", "Model B")):
        ok = C[:, j] >= K["min_slice_positif"]
        H["hasil"][m] = {"terdeteksi": int(ok.sum()), "terlewat": int((~ok).sum()),
                         "sensitivitas": [float(ok.mean()), *map(float, wilson(int(ok.sum()), len(ok)))],
                         "irisan_positif_median": float(np.median(C[:, j])),
                         "pasien_terlewat": [{"kode": k, "irisan": int(q), "irisan_positif": int(c)}
                                             for k, q, c, o in zip(P, n, C[:, j], ok) if not o]}
    (OUT / "laporan_ich.json").write_text(json.dumps(H, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(H, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"siapkan": siapkan, "geladi": geladi, "laporan": laporan, "jalan": lambda: jalan(sys.argv[2])}[sys.argv[1]]()
