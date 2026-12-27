"""
cek_web_per_pasien.py - Cek /detect_patient terhadap evaluasi, HANYA pasien validasi.

Memastikan konfigurasi web = KUNCI.json, dan keputusan web = hasil evaluasi pada
pasien validasi yang sama. Data uji tidak disentuh.
  py src/cek_web_per_pasien.py --simpan FOLDER   (FOLDER: tempat PNG contoh, di luar repo)
"""
import argparse
import io
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

AKAR = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(AKAR / "src"), str(AKAR / "deploy_model")]


def png(g):
    return cv2.imencode(".png", g)[1].tobytes()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--simpan", required=True)
    simpan = Path(ap.parse_args().simpan).resolve()
    os.chdir(AKAR)
    from patient_eval import OUT, baca_zip, dari_bytes
    K = json.load(open(OUT / "KUNCI.json"))
    d = pd.read_csv(OUT / "val_prediksi_slice.csv").sort_values(["pat", "urutan"])
    assert set(d.split) == {"val"}
    p = d.groupby("pat").label.max().reset_index().groupby("label").sample(5, random_state=1)
    d = d[d.pat.isin(p.pat)].reset_index(drop=True)
    citra = {i: dari_bytes(r) for i, r in baca_zip(d.id)}

    os.chdir(AKAR / "deploy_model")
    import app as w
    from fastapi.testclient import TestClient
    assert (w.PASIEN_GATE_KONTRAS, w.PASIEN_GATE_KETAJAMAN, w.THRESHOLD_A, w.THRESHOLD_B, w.PASIEN_MIN_POSITIF) == (
        K["gate_kontras"], K["gate_ketajaman"], K["ambang_slice_a"], K["ambang_slice_b"], K["min_slice_positif"])
    assert (w.CONTRAST_THRESHOLD, w.BLUR_THRESHOLD) == (K["gate_kontras"], K["gate_ketajaman"])   # mode Tunggal
    S = json.load(open(AKAR / OUT / "test_laporan_akhir.json"))["hasil"]["Sistem"]
    for a, b in (("sensitivitas", "sens"), ("spesifisitas", "spes"), ("ppv", "ppv"), ("npv", "npv")):
        assert w.PASIEN_KINERJA[a] == round(100 * S[b][0], 1), a
    print("konfigurasi web = KUNCI.json, angka kinerja = laporan uji")

    c = TestClient(w.app)
    kirim = lambda L: c.post("/detect_patient", files=[("images", (f"irisan_{i + 1}", b)) for i, b in enumerate(L)])
    beda_irisan = beda_pasien = 0; maks = cam = 0.0
    for n, (_, q) in enumerate(d.groupby("pat"), 1):
        L = [png(citra[i]) for i in q.id]
        (simpan / f"pasien_{n}").mkdir(parents=True, exist_ok=True)
        for u, b in enumerate(L, 1): (simpan / f"pasien_{n}" / f"irisan_{u}.png").write_bytes(b)
        r = kirim(L).json()
        jb = (q.kontras < K["gate_kontras"]) | (q.blur < K["gate_ketajaman"])
        prob = q.prob_b.where(jb, q.prob_a).to_numpy()
        pos = (prob >= np.where(jb, K["ambang_slice_b"], K["ambang_slice_a"]))
        assert r["count"] + len(r["duplicates"]) == len(q) and not r["failed"]
        ix = [x["index"] for x in r["results"]]
        maks = max(maks, np.abs(np.array([x["probability"] for x in r["results"]]) - prob[ix]).max())
        beda_irisan += sum(x["hasICH"] != pos[i] or x["clahe_applied"] != jb.iloc[i] for i, x in zip(ix, r["results"]))
        beda_pasien += r["patient_positive"] != (pos.sum() >= K["min_slice_positif"])
        # Grad-CAM harus memakai jalur dan input yang sama dengan keputusan irisannya
        for x in [x for x in r["results"] if x["hasICH"]][:3]:
            g = c.post("/detect_gradcam", files=[("image", ("a", L[x["index"]]))],
                       data={"apply_clahe": str(x["clahe_applied"]).lower(), "per_pasien": "true"}).json()
            assert g["hasICH"] and g["heatmap"]; cam = max(cam, abs(g["probability"] - x["probability"]))
        print(f"pasien_{n}: label {q.label.max()} | web {r['positive_slices']}/{r['count']} | evaluasi {pos.sum()}/{len(q)} | kembar {len(r['duplicates'])}")
    print(f"irisan berbeda {beda_irisan}/{len(d)}, pasien berbeda {beda_pasien}/10, selisih probabilitas maks {maks:.4f}")
    print(f"Grad-CAM: selisih probabilitas maks {cam:.4f}"); assert beda_pasien == beda_irisan == 0 and cam < 0.005
    # Bulk: gate per citra = saran /assess lalu /detect; true/false tetap memaksa satu jalur
    q = d.groupby("pat").head(5); L5 = [png(citra[i]) for i in q.id]; F = [("images", (f"{i}.png", b)) for i, b in enumerate(L5)]
    for mode in ("auto", None, "false", "true"):
        r = c.post("/detect_batch", files=F, data={"apply_clahe": mode} if mode else {}).json(); beda = 0; dp = 0.0
        for b, x in zip(L5, r["results"]):
            saran = c.post("/assess", files=[("image", ("a.png", b))]).json()["recommend_clahe"] if mode in ("auto", None) else mode == "true"
            y = c.post("/detect", files=[("image", ("a.png", b))], data={"apply_clahe": str(saran).lower()}).json()
            beda += x["clahe_applied"] != saran or x["hasICH"] != y["hasICH"]; dp = max(dp, abs(x["probability"] - y["probability"]))
        print(f"Bulk {mode or 'bawaan'}: {r['summary']}, beda dengan Tunggal {beda}/{len(L5)}, selisih maks {dp:.4f}"); assert beda == 0

    def tolak(nama, L, kode=400):
        r = kirim(L); print(f"{nama}: {r.status_code} {r.json().get('error', '')[:110]}"); assert r.status_code == kode
    tolak("19 irisan", L[:19]); tolak("61 irisan", (L * 3)[:61]); tolak("1 irisan x 25", L[:1] * 25)
    r = kirim(L + [b"rusak", L[0]]).json()
    assert len(r["failed"]) == 1 and len(r["duplicates"]) >= 1; print("berkas rusak dilaporkan, irisan kembar dihitung sekali")
    semua = list(dict.fromkeys(png(g) for g in citra.values()))
    for n in (20, 23, 24, 55, 56, 60):
        r = kirim(semua[:n]).json(); print(f"{n} irisan: {len(r['warnings'])} peringatan")
        assert r["count"] == n and len(r["warnings"]) == (n > 55 or n < 24)
        assert r["blurry_slices"] == sum(x["blurry"] for x in r["results"]) and all(x["clahe_applied"] for x in r["results"] if x["blurry"])
    b16 = cv2.imencode(".png", np.full((384, 384), 3000, np.uint16))[1].tobytes()
    assert "16-bit" in kirim(L + [b16]).json()["failed"][0]["alasan"]; print("PNG 16-bit ditolak")
    # citra yang HANYA buram: Tunggal menyarankan CLAHE + peringatan, Per Pasien ke Model B
    q = d[(d.blur < K["gate_ketajaman"]) & (d.kontras >= K["gate_kontras"])]
    r = c.post("/assess", files=[("image", ("a.png", png(citra[q.id.iloc[0]])))]).json()
    assert r["recommend_clahe"] and r["warnings"] and r["reason"] == "ketajaman rendah (buram)"
    assert w.prediksi_pasien([citra[q.id.iloc[0]]])[0]["model"] == "B"
    print(f"hanya buram ({len(q)} contoh): Tunggal menyarankan CLAHE + peringatan, Per Pasien memakai Model B")
    f = [("images", ("a.png", L[0]))]
    assert c.post("/detect_batch", files=f).status_code == 200 and c.post("/detect", files=[("image", ("a.png", L[0]))]).status_code == 200
    print("mode Tunggal dan Bulk tetap berjalan")


if __name__ == "__main__":
    main()
