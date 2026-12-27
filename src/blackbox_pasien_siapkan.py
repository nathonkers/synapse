r"""
blackbox_pasien_siapkan.py - Berkas uji dan HARAPAN black-box mode Per Pasien (tanpa model).

Hanya pasien VALIDASI RSNA; data uji dan citra RS tidak dipakai. Harapan dihitung dari
val_prediksi_slice.csv + KUNCI.json SEBELUM web dijalankan. Keluaran di luar repo (citra).
  py src/blackbox_pasien_siapkan.py FOLDER  lalu  node src/blackbox_pasien.mjs FOLDER
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from patient_eval import OUT, baca_zip, dari_bytes

F = Path(sys.argv[1]); shutil.rmtree(F / "kasus", ignore_errors=True)
K = json.load(open(OUT / "KUNCI.json"))
d = pd.read_csv(OUT / "val_prediksi_slice.csv").sort_values(["pat", "urutan"]); assert set(d.split) == {"val"}
d["buram"] = d.blur < K["gate_ketajaman"]; d["b"] = (d.kontras < K["gate_kontras"]) | d.buram
d["pos"] = np.where(d.b, d.prob_b >= K["ambang_slice_b"], d.prob_a >= K["ambang_slice_a"])
g = d.groupby("pat").agg(n=("id", "size"), pos=("pos", "sum"), k=("kontras", lambda v: (v < K["gate_kontras"]).mean()), t=("buram", "mean"))
ambil = lambda m: g[m].sample(1, random_state=7).index[0]
S = {"n24": ambil(g.n == 24), "n54": ambil(g.n == g.n.max()), "banyak": ambil(g.n.between(30, 40) & g.pos.between(8, 20)),
     "nol": ambil(g.n.between(30, 40) & (g.pos == 0)), "dua": ambil(g.n.between(28, 40) & (g.pos == 2)),
     "tiga": ambil(g.n.between(28, 40) & (g.pos == 3)), "kontras": g.k.idxmax(), "buram": g.t.idxmax()}
Q = {k: d[d.pat == p].to_dict("records") for k, p in S.items()}
citra = {i: dari_bytes(r) for i, r in baca_zip({r["id"] for q in Q.values() for r in q})}
png = lambda x: cv2.imencode(".png", x)[1].tobytes()
KASUS = []


def kasus(no, nama, isi, harap_teks, tolak=None, tambahan=(), tanpa_banding=False, ekst="png"):
    """isi: daftar rekaman irisan; tambahan: (nama_berkas, bytes, jenis) diletakkan setelah irisan."""
    o = F / "kasus" / no; o.mkdir(parents=True); berkas, unik = [], {}
    for u, r in enumerate(isi, 1):
        n = f"irisan_{u}.{ekst}"; x = citra[r["id"]]
        (o / n).write_bytes(png(x) if ekst == "png" else cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        berkas.append(n); unik.setdefault(hashlib.sha256(x.tobytes()).hexdigest(), r)
    jenis = [j for *_, j in tambahan]
    for n, b, _ in tambahan: (o / n).write_bytes(b); berkas.append(n)
    v = list(unik.values())
    h = {"tolak": tolak} if tolak else {
        "irisan": len(v), "kembar": len(isi) - len(v), "rusak": jenis.count("rusak"), "bukan_citra": jenis.count("bukan"),
        "positif": None if tanpa_banding else int(sum(r["pos"] for r in v)), "clahe": None if tanpa_banding else int(sum(r["b"] for r in v)),
        "buram": None if tanpa_banding else int(sum(r["buram"] for r in v))}
    if not tolak:
        n = len(v) + h["rusak"]; h["peringatan"] = "panjang" if n > 55 else "pendek" if n < 24 else None
    KASUS.append({"no": no, "skenario": nama, "berkas": berkas, "harapan_teks": harap_teks, "harap": h})


rusak = ("irisan_90.png", png(citra[Q["nol"][0]["id"]])[:300], "rusak")
gab = lambda n: (Q["n54"] + [r for r in Q["banyak"] + Q["nol"]])[:n]
unik_gab = []                                               # gabungan tanpa irisan kembar, agar jumlahnya tepat
for r in Q["n54"] + Q["banyak"] + Q["nol"]:
    if not any(np.array_equal(citra[r["id"]], citra[s["id"]]) for s in unik_gab): unik_gab.append(r)
U = lambda n: unik_gab[:n]
proses = "Diproses; jumlah dan keputusan sama dengan evaluasi validasi, tanpa peringatan jumlah"
kasus("1a", "Seri valid 24 irisan (seri utuh)", Q["n24"], proses)
kasus("1b", "Seri valid 54 irisan (seri utuh terpanjang di validasi)", Q["n54"], proses)
kasus("1c", "Batas atas 55 irisan (gabungan)", U(55), proses)
kasus("1d", "Seri valid berformat JPG", Q["banyak"], "Diproses, tanpa peringatan jumlah", tanpa_banding=True, ekst="jpg")
for no, n in (("2a", 10), ("2b", 19), ("2c", 61)):
    kasus(no, f"{n} irisan", U(n), "Ditolak dengan pesan 20–60 irisan, tanpa hasil", tolak="20–60")
for no, n in (("3a", 20), ("3b", 23), ("3c", 56), ("3d", 60)):
    kasus(no, f"{n} irisan", U(n), f"Diproses dengan peringatan seri lebih {'pendek' if n < 24 else 'panjang'}")
p2 = [r for r in Q["dua"] if r["pos"]]
kasus("4a", "Tiga irisan kembar di dalam seri", Q["banyak"] + Q["banyak"][:3], "Irisan kembar dihitung sekali dan diberitahukan")
kasus("4b", "2 irisan positif, salah satunya diunggah 3 kali", Q["dua"] + [p2[0]] * 2, "Tetap 2 irisan positif, tidak menjadi indikasi perdarahan")
kasus("4c", "Satu irisan diunggah 25 kali", [Q["banyak"][5]] * 25, "Ditolak karena hanya 1 irisan berbeda", tolak="Yang dapat dipakai: 1")
kasus("5a", "Satu PNG rusak di dalam seri", Q["nol"], "Berkas rusak disebutkan namanya, irisan lain tetap dianalisis", tambahan=[rusak])
kasus("5b", "Berkas .dcm dan .txt tercampur di dalam seri", Q["nol"], "Berkas bukan citra diabaikan dan diberitahukan",
      tambahan=[("a.dcm", b"DICM" * 50, "bukan"), ("b.txt", b"teks", "bukan")])
kasus("5c", "20 berkas, 1 di antaranya rusak", U(19), "Ditolak karena hanya 19 irisan terbaca", tolak="Yang dapat dipakai: 19", tambahan=[rusak])
kasus("5d", "Semua berkas .txt (25 berkas)", [], "Ditolak dengan pesan format", tolak="bukan PNG/JPG", tambahan=[(f"t{i}.txt", b"teks", "bukan") for i in range(25)])
kasus("5e", "Satu PNG 16-bit di dalam seri", Q["nol"], "Irisan 16-bit ditolak dengan alasan, irisan lain dianalisis",
      tambahan=[("irisan_91.png", png(np.full((384, 384), 3000, np.uint16)), "rusak")])
kasus("6a", "Banyak irisan positif", Q["banyak"], "Terindikasi Perdarahan")
kasus("6b", "Tidak ada irisan positif", Q["nol"], "Tidak Memenuhi Batas Indikasi")
kasus("6c", "Tepat 2 irisan positif", Q["dua"], "Tidak Memenuhi Batas Indikasi, irisan positif tetap ditampilkan")
kasus("6d", "Tepat 3 irisan positif", Q["tiga"], "Terindikasi Perdarahan")
kasus("7a", "Seri dengan irisan berkontras rendah terbanyak", Q["kontras"], "Semua irisan berkontras rendah lewat jalur CLAHE dan jumlahnya ditampilkan")
kasus("7b", "Seri dengan irisan kurang tajam terbanyak", Q["buram"], "Jumlah irisan kurang tajam benar dan peringatan tampil")
json.dump(KASUS, open(F / "kasus.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k in KASUS: print(k["no"], len(k["berkas"]), k["harap"])
