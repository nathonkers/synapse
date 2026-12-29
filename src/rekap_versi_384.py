r"""
rekap_versi_384.py - Set 2 (3.000) dan ICHRSISM (1.403) dengan web versi 384x384, dijalankan LOKAL.

Versi lama = gate dan masukan model pada ukuran asli (prediksi tersimpan di *_LOKAL.npz, gate 72,2/255).
Tabel manual dan rekap_uji_rs.json tidak disentuh. Keluaran hanya angka gabungan; prediksi per citra tidak dilacak git.
  py src/rekap_versi_384.py SET2.xlsx
"""
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rekap_uji_rs import AKAR, DIR, OUT, ik_pasien, lembar


def main(xlsx):
    os.chdir(AKAR / "deploy_model"); sys.path.insert(0, os.getcwd())
    import app as w
    from PIL import Image
    man = {f"rs_{r['new_filename'][:5]}": r["patient"] for r in csv.DictReader(open("F:/RS_TEST/manifest_rs.csv", encoding="utf-8-sig"))}
    ich = {r["new_filename"][:4] + "_ich": r["patient"] for r in csv.DictReader(open("F:/ICH_RSISM_manifest.csv", encoding="utf-8-sig"))}
    H = {"versi_lama": "gate dan masukan model pada ukuran asli 512x512", "versi_baru": "gate, CLAHE, dan masukan model pada 384x384 INTER_AREA", "ik": "bootstrap per pasien 10.000x seed 42"}
    for n in ("set2", "ich"):
        d = np.load(OUT / f"{n}_LOKAL.npz"); f = [str(q) for q in d["f"]]
        if n == "set2":
            T = lembar(xlsx); assert set(T) == set(f); b = np.array([T[q].get("B", "") for q in f]); ada, y, p = b != "", b == "Perdarahan", np.array([man[q] for q in f])
        else: ada, y, p = np.ones(len(f), bool), np.ones(len(f), bool), np.array([ich[q] for q in f])

        def baca(q):
            with Image.open(DIR[n] / f"{q}.jpg") as i: return w.ke_384(i)
        R = []
        with ThreadPoolExecutor(8) as ex:
            for i in range(0, len(f), 256): R += w.prediksi_pasien(list(ex.map(baca, f[i:i + 256])))
        s0 = (d["kontras"] < 72.2) | (d["blur"] < 255); lama = np.where(s0, d["pb"] >= d["thr"][1], d["pa"] >= d["thr"][0])
        baru, s1 = np.array([r["hasICH"] for r in R]), np.array([r["clahe_applied"] for r in R])
        np.savez(OUT / f"{n}_versi384_LOKAL.npz", f=f, prob=[r["probability"] for r in R], positif=baru, clahe=s1)

        def hitung(q):
            r = {"TP": int((q & y & ada).sum()), "FN": int((~q & y & ada).sum()), "FP": int((q & ~y & ada).sum()), "TN": int((~q & ~y & ada).sum())}
            k = ik_pasien((q == y)[ada], y[ada], p[ada]); return {**r, **{a: k[a] for a in ("sens", "spes") if a in k}}
        H[n] = {"citra_berlabel": int(ada.sum()), "pasien": len(set(p[ada])), "persen_clahe": [round(100 * float(s[ada].mean()), 1) for s in (s0, s1)], "jalur_berubah": int((s0 != s1)[ada].sum()),
                "keputusan_berubah": int((lama != baru)[ada].sum()), "jadi_benar": int(((lama != y) & (baru == y) & ada).sum()), "jadi_salah": int(((lama == y) & (baru != y) & ada).sum()), "lama": hitung(lama), "baru": hitung(baru)}
    (OUT / "rekap_versi_384.json").write_text(json.dumps(H, indent=1), encoding="utf-8"); print(json.dumps(H))


if __name__ == "__main__":
    main(sys.argv[1])
