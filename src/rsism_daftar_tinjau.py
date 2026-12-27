r"""
rsism_daftar_tinjau.py - Pasien RSISM di luar 39 ICHRSISM yang punya tanda perdarahan di Set 2.

  py src/rsism_daftar_tinjau.py "Manual Testing Synapse.xlsx"

Hanya kolom label (B) yang dibaca; kolom prediksi dan berkas prediksi model tidak dipakai.
Keluaran lokal: daftar berkode (tanpa nama) dan kunci nama terpisah untuk dokter.
"""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rekap_uji_rs import lembar

OUT = Path("results/rsism_pasien")
label = {k: v.get("B", "") for k, v in lembar(sys.argv[1]).items()}
peta = {r["nama"]: r for r in csv.DictReader(open(OUT / "peta_kode_RAHASIA.csv", encoding="utf-8"))}
P = {}
for r in csv.DictReader(open("F:/RS_TEST/manifest_rs.csv", encoding="utf-8-sig")):
    no = int(re.search(r"-(\d+)\.jpg$", r["new_filename"])[1])
    P.setdefault(r["patient"], []).append((no, label[f"rs_{r['new_filename'][:5]}"]))
tanda = {p: sorted(n for n, b in v if b == "Perdarahan") for p, v in P.items()}
tanda = {p: n for p, n in tanda.items() if n}
luar = sorted((peta[p]["kode"], p) for p in tanda if peta[p]["grup"] == "lain")
with open(OUT / "daftar_tinjau_LOKAL.csv", "w", newline="", encoding="utf-8-sig") as a, \
     open(OUT / "daftar_tinjau_kunci_nama_RAHASIA.csv", "w", newline="", encoding="utf-8-sig") as b:
    a, b = csv.writer(a), csv.writer(b)
    a.writerow(["kode", "irisan_ditandai_perdarahan", "irisan_dinilai_di_set2", "nomor_irisan_seri2", "status_dokter"])
    b.writerow(["kode", "nama_folder"])
    for k, p in luar:
        a.writerow([k, len(tanda[p]), len(P[p]), " ".join(map(str, tanda[p])), ""]); b.writerow([k, p])
print("pasien bertanda perdarahan di Set 2:", len(tanda), "| termasuk 39:", len(tanda) - len(luar), "| di luar 39:", len(luar))
print("irisan bertanda di luar 39:", sum(len(tanda[p]) for _, p in luar), "| seri tidak utuh:", sum(peta[p]["status"] != "utuh" for _, p in luar))
print(", ".join(f"{k} ({len(tanda[p])}/{len(P[p])})" for k, p in luar))
