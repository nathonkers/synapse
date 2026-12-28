r"""
uji_waktu_siapkan.py - Citra untuk uji waktu respons (tanpa model). Hanya pasien VALIDASI RSNA.

100 citra (100 pasien berbeda, 50 irisan perdarahan + 50 nonperdarahan), 30 seri pasien lain,
berkas salah, dan bahan cek manual (10 citra, 5 pasien) TANPA prediksi. Seed 42.
  py src/uji_waktu_siapkan.py FOLDER
"""
import csv, json, shutil, sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from patient_eval import OUT, baca_zip, dari_bytes

F = Path(sys.argv[1]); C = Path("results/uji_lanjutan/cek_manual_LOKAL")
assert not C.exists() and not (F / "citra").exists(), "sudah ada; tidak ditimpa"
K = json.load(open(OUT / "KUNCI.json")); d = pd.read_csv(OUT / "val_prediksi_slice.csv").sort_values(["pat", "urutan"])
assert set(d.split) == {"val"}
rng = np.random.default_rng(42); gagal = set(pd.read_csv(OUT / "val_gagal.csv").id); d = d[~d.id.isin(gagal)]
b = (d.kontras < K["gate_kontras"]) | (d.blur < K["gate_ketajaman"])
d["pos"] = np.where(b, d.prob_b >= K["ambang_slice_b"], d.prob_a >= K["ambang_slice_a"]); d["b"] = b
n = d.groupby("pat").id.size(); pas = rng.permutation(sorted(n[n.between(20, 60)].index)); seri, sisa = list(pas[:30]), pas[30:]
pilih, ada = [], set(d[d.label == 1].pat)
for lab, kand in ((1, [p for p in sisa if p in ada][:50]), (0, [p for p in sisa if p not in ada][:50])):
    for p in kand: pilih.append(d[(d.pat == p) & (d.label == lab)].sample(1, random_state=int(rng.integers(1e9))).iloc[0])
pilih = [pilih[i] for i in rng.permutation(100)]; assert len({x.pat for x in pilih}) == 100
tuju, H = {}, {"citra": {}, "seri": {}}
for i, x in enumerate(pilih, 1): tuju[x.id] = F / "citra" / f"citra_{i:03d}.png"; H["citra"][f"citra_{i:03d}"] = {"pos": bool(x.pos), "clahe": bool(x.b)}
for i, p in enumerate(seri, 1):
    q = d[d.pat == p]; H["seri"][f"pasien_{i:02d}"] = {"n": len(q), "pos": int(q.pos.sum()), "clahe": int(q.b.sum())}
    for j, s in enumerate(q.id, 1): tuju[s] = F / "seri" / f"pasien_{i:02d}" / f"irisan_{j:02d}.png"
for t in tuju.values(): t.parent.mkdir(parents=True, exist_ok=True)
for s, raw in baca_zip(tuju): assert cv2.imwrite(str(tuju[s]), dari_bytes(raw))
(F / "harapan.json").write_text(json.dumps(H))
B = F / "berkas"; B.mkdir(); png = (F / "citra/citra_001.png").read_bytes()
(B / "catatan.txt").write_text("bukan citra"); (B / "dokumen.pdf").write_bytes(b"%PDF-1.4\nbukan citra")
(B / "teks_berakhiran.png").write_text("ini teks, bukan PNG"); (B / "terpotong.png").write_bytes(png[:len(png) // 3]); (B / "kosong.png").write_bytes(b"")
cv2.imwrite(str(B / "terlalu_besar.png"), np.random.default_rng(1).integers(0, 256, (2200, 2200, 3), np.uint8))
print("berkas besar MB", round((B / "terlalu_besar.png").stat().st_size / 2**20, 1), "| citra", len(pilih), "| seri", len(seri), "| irisan per seri", min(v["n"] for v in H["seri"].values()), "-", max(v["n"] for v in H["seri"].values()))
ci, ps = sorted(rng.choice(100, 10, replace=False) + 1), sorted(rng.choice(30, 5, replace=False) + 1); C.mkdir(parents=True); (C / "citra").mkdir()
for i in ci: shutil.copy2(F / f"citra/citra_{i:03d}.png", C / "citra")
for i in ps: shutil.copytree(F / f"seri/pasien_{i:02d}", C / f"pasien_{i:02d}")
with open(C / "formulir.csv", "w", newline="", encoding="utf-8-sig") as h:
    w = csv.writer(h); w.writerow(["berkas", "mode", "hasil_di_web", "probabilitas_atau_jumlah_irisan_positif", "jalur_CLAHE", "waktu_detik", "catatan"])
    w.writerows([[f"citra_{i:03d}.png", "Tunggal"] + [""] * 5 for i in ci] + [[f"pasien_{i:02d}", "Per Pasien"] + [""] * 5 for i in ps])
