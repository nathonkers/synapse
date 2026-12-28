r"""
smc_pasien.py - Uji per pasien pada seri CT utuh RSUD SMC dengan konfigurasi KUNCI.json.

  py src/smc_pasien.py siapkan   -> pilih seri + kode acak (LOKAL), tanpa model
  py src/smc_pasien.py jalan     -> SATU KALI (butuh RENCANA.json dan berkas ini ter-commit)
  py src/smc_pasien.py laporan   -> hitung hasil dari prediksi tersimpan

Tidak pernah mencetak nama. Praproses, model, dan gate dipakai ulang dari rsism_pasien.py.
"""
import csv
import hashlib
import json
import re
import secrets
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from rsism_pasien import AKAR, K, baca, muat_model, prediksi

OUT, SMC = AKAR / "results/smc_pasien", Path("F:/RSUD SMC Singaparna")
RENCANA, PETA, PRED = OUT / "RENCANA.json", OUT / "peta_kode_RAHASIA.csv", OUT / "prediksi_LOKAL.csv"
LABEL = Path("F:/CT SCAN ONLY/DATASET_RS")
# Akhir seri pertama untuk folder yang gambar 512x512 abu-abunya berlanjut setelah seri aksial
# (scout kedua atau gambar pengukuran). Ditetapkan dari tinjauan gambar, kunci = jumlah gambar di folder.
AKHIR = {28: 23, 40: 19, 46: 19}
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()


def siapkan():
    assert not PETA.exists(), "peta sudah ada; tidak ditimpa"
    pernah = {md5(f) for f in (LABEL / "images").iterdir()}
    dipakai, seri, keluar = set(), [], 0
    for p in sorted(x for x in SMC.iterdir() if x.is_dir()):
        F = {}
        for x in p.iterdir():
            if x.suffix.lower() in (".jpg", ".png"):
                with Image.open(x) as im: uk, md = im.size, im.mode
                if uk != (208, 256): F[int(re.search(r"\d+", x.stem)[0])] = (x, uk == (512, 512) and md == "L")
        assert sorted(F) == list(range(len(F)))
        ambil = lambda a, z: [F[i][0] for i in range(a, z + 1)]
        akhir = AKHIR.get(len(F)) or next((i - 1 for i in range(1, len(F)) if not F[i][1]), len(F) - 1)
        s = ambil(1, akhir)                                            # se000 = scout, tidak dianalisis
        if s and md5(s[0]) in dipakai: s = ambil(21, 39)               # seri pertama sudah milik folder lain
        unik = {}
        for x in s: unik.setdefault(md5(x), x)
        if not unik: keluar += 1; continue
        assert not dipakai & set(unik); dipakai |= set(unik)
        seri.append((p.name.upper().endswith("_ICH"), list(unik.values()), bool(set(unik) & pernah), p.name, len(s) - len(unik)))
    secrets.SystemRandom().shuffle(seri)
    with open(PETA, "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h); w.writerow(["kode", "label", "n_irisan", "di_labels_csv", "berkas", "nama"])
        for i, (l, s, t, n, _) in enumerate(seri, 1): w.writerow([f"SMC{i:02d}", int(l), len(s), int(t), "|".join(map(str, s)), n])
    r = {}
    for l, s, t, _, _ in seri:
        k = f"{'20-60' if 20 <= len(s) <= 60 else 'di luar 20-60'} | {'perdarahan' if l else 'nonperdarahan'}"; r[k] = r.get(k, 0) + 1
    print(json.dumps({"seri": len(seri), "folder_tanpa_seri_aksial": keluar, "rincian": r, "panjang": sorted(len(s[1]) for s in seri),
                      "irisan_ganda_dalam_seri": sum(s[4] for s in seri), "tidak_ada_di_labels_csv": [sum(not s[2] and s[0] == v for s in seri) for v in (True, False)]}))


def jalan():
    assert not PRED.exists(), "sudah pernah dijalankan; satu kali saja"
    for p in (RENCANA, Path(__file__), AKAR / "src/rsism_pasien.py"):
        g = lambda *c: subprocess.run(["git", *c, str(p)], cwd=AKAR, capture_output=True, text=True)
        assert g("ls-files", "--error-unmatch").returncode == 0 and not g("status", "--porcelain", "--").stdout, "commit dulu"
    assert hashlib.sha256(PETA.read_bytes()).hexdigest() == json.load(open(RENCANA, encoding="utf-8"))["sha256_daftar_seri"]
    app, baris = muat_model(), []
    for r in csv.DictReader(open(PETA, encoding="utf-8")):
        X = [baca(f) for f in r["berkas"].split("|")]
        baris += [[r["kode"], j, *v] for j, v in enumerate(zip(*prediksi(app, X)), 1)]
    with open(PRED, "x", newline="") as h:
        w = csv.writer(h); w.writerow(["kode", "irisan", "prob_a", "prob_b", "kontras", "blur"]); w.writerows(baris)
    print("tersimpan:", len({b[0] for b in baris}), "seri,", len(baris), "irisan")


def kembar(m, batas=0.98):
    """Seri yang sama tetapi berkasnya diekspor ulang (MD5 berbeda). Hanya memakai citra, bukan hasil model.
    Yang dibuang: salinan yang tidak ada di labels.csv."""
    import cv2

    def n(g):
        y, x = np.where(g > 60); h = cv2.resize(g[y.min():y.max() + 1, x.min():x.max() + 1], (96, 96), interpolation=cv2.INTER_AREA).astype(float).ravel()
        return (h - h.mean()) / h.std()
    Z = {r["kode"]: np.array([n(g) for g in map(baca, r["berkas"].split("|")) if (g > 60).sum() > 500]) for r in csv.DictReader(open(PETA, encoding="utf-8"))}
    k, P = list(Z), []
    for i, a in enumerate(k):
        P += [(float(np.median((Z[a] @ Z[b].T / 9216).max(1))), a, b) for b in k[i + 1:]]
    P.sort(reverse=True); buang = set()
    for r, a, b in P:
        if r >= batas:
            calon = [q for q in (a, b) if m.set_index("kode").di_labels_csv[q] == 0]; assert len(calon) == 1; buang |= set(calon)
    return buang, [round(p[0], 3) for p in P[:3]]


def laporan():
    import pandas as pd
    from manual_test_eval import wilson
    from pasien_baru_dan_persen import N, bobot, ik
    from patient_eval_rules import auc_bobot
    m = pd.read_csv(PETA).drop(columns=["nama", "berkas"]); d = pd.read_csv(PRED)
    d["clahe"] = (d.kontras < K["gate_kontras"]) | (d.blur < K["gate_ketajaman"])
    d["Model A"], d["Model B"] = d.prob_a >= K["ambang_slice_a"], d.prob_b >= K["ambang_slice_b"]
    d["Sistem"] = np.where(d.clahe, d["Model B"], d["Model A"])
    M = ("Sistem", "Model A", "Model B")
    m = m.merge(d.groupby("kode")[["clahe", *M]].sum().reset_index(), on="kode"); dalam = m.n_irisan.between(20, 60)
    assert m.n_irisan.sum() == len(d)
    buang, mirip = kembar(m); unik = ~m.kode.isin(buang)

    def hitung(q):
        y = q.label.to_numpy(); r = {"pasien": len(q), "perdarahan": int(y.sum()), "irisan": int(q.n_irisan.sum()),
                                     "persen_irisan_lewat_clahe": float(100 * q.clahe.sum() / q.n_irisan.sum())}
        for k in M:
            c = q[k].to_numpy(); p = c >= K["min_slice_positif"]
            tp, fn, fp, tn = (int(v.sum()) for v in (p & (y == 1), ~p & (y == 1), p & (y == 0), ~p & (y == 0)))
            h = r[k] = dict(TP=tp, TN=tn, FP=fp, FN=fn)
            h["sensitivitas"] = [tp / (tp + fn), *map(float, wilson(tp, tp + fn))] if tp + fn else None
            h["spesifisitas"] = [tn / (tn + fp), *map(float, wilson(tn, tn + fp))] if tn + fp else None
            h["auc"] = [float(auc_bobot(y, c, np.ones((1, len(y))))[0]), *ik(auc_bobot(y, c, bobot(y)))] if 0 < y.sum() < len(y) else None
            h["irisan_positif_perdarahan"], h["irisan_positif_nonperdarahan"] = (sorted(map(int, c[y == v])) for v in (1, 0))
        return r
    H = {"ik": f"Wilson 95% untuk proporsi; AUC bootstrap pasien {N}x terstratifikasi seed 42",
         "koreksi_setelah_dijalankan": f"{len(buang)} seri adalah salinan ekspor ulang dari folder lain (MD5 berbeda, kemiripan tertinggi antarseri {mirip}); dikeluarkan berdasarkan citra. Prediksi tidak dijalankan ulang.",
         "tanpa_seri_kembar": {"di_luar_20_60": hitung(m[~dalam & unik]), "dalam_20_60": hitung(m[dalam & unik])},
         "hanya_yang_ada_di_labels_csv": {"di_luar_20_60": hitung(m[~dalam & (m.di_labels_csv == 1)]), "dalam_20_60": hitung(m[dalam & (m.di_labels_csv == 1)])},
         "seperti_dijalankan_44_seri": {"di_luar_20_60": hitung(m[~dalam]), "dalam_20_60": hitung(m[dalam])}}
    (OUT / "laporan.json").write_text(json.dumps(H, indent=1), encoding="utf-8"); print(json.dumps(H))


if __name__ == "__main__":
    {"siapkan": siapkan, "jalan": jalan, "laporan": laporan}[sys.argv[1]]()
