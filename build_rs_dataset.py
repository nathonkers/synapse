"""
build_rs_dataset.py
-------------------
Kumpulkan data CT scan RS lokal (RSUD SMC Singaparna) jadi satu dataset rapi
dengan nama anonim (tanpa nama pasien) + label.

ICH    : dari F:/CT SCAN ONLY/ICH/<pasien>/*.jpg  (sudah disortir manual + validasi dokter)
NORMAL : dari F:/RSUD SMC Singaparna/<pasien tanpa _ICH>/se001..se019.jpg

Output:
  <out>/images/  -> semua jpg dengan nama anonim
  <out>/labels.csv -> filename, label, source, patient_anon, original_slice
"""
import argparse
import shutil
import re
from pathlib import Path
import csv

# rentang slice valid untuk NORMAL (potongan otak axial)
SLICE_MIN, SLICE_MAX = 1, 19


def slice_num(fname):
    """Ambil nomor dari nama 'se005.jpg' -> 5. Return None kalau bukan format se###."""
    m = re.match(r"se(\d+)\.jpg$", fname, re.IGNORECASE)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ich_dir", default=r"F:\CT SCAN ONLY\ICH",
                    help="folder berisi subfolder pasien ICH")
    ap.add_argument("--normal_root", default=r"F:\RSUD SMC Singaparna",
                    help="folder berisi folder semua pasien (normal = tanpa _ICH)")
    ap.add_argument("--out", default=r"F:\CT SCAN ONLY\DATASET_RS",
                    help="folder output")
    args = ap.parse_args()

    out = Path(args.out)
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    rows = []
    n_ich = 0
    n_normal = 0

    # ---------------- ICH ----------------
    print("=== Mengumpulkan ICH (semua slice di tiap subfolder) ===")
    ich_root = Path(args.ich_dir)
    ich_patients = sorted([d for d in ich_root.iterdir() if d.is_dir()])
    for pi, pdir in enumerate(ich_patients, 1):
        pid = f"ich_p{pi:02d}"
        jpgs = sorted(pdir.glob("*.jpg"))
        for j in jpgs:
            sn = slice_num(j.name)
            sn_str = f"se{sn:03d}" if sn is not None else j.stem
            new_name = f"rs_{pid}_{sn_str}.jpg"
            shutil.copy2(j, img_out / new_name)
            rows.append({"filename": new_name, "label": 1, "source": "RS_local",
                         "patient_anon": pid, "original_slice": j.name})
            n_ich += 1
        print(f"  {pdir.name:30s} -> {len(jpgs)} slice ICH (anon: {pid})")

    # ---------------- NORMAL ----------------
    print(f"\n=== Mengumpulkan NORMAL (se{SLICE_MIN:03d}-se{SLICE_MAX:03d}, folder tanpa _ICH) ===")
    normal_root = Path(args.normal_root)
    all_folders = sorted([d for d in normal_root.iterdir() if d.is_dir()])
    normal_folders = [d for d in all_folders if not d.name.upper().endswith("_ICH")]
    for pi, pdir in enumerate(normal_folders, 1):
        pid = f"normal_p{pi:02d}"
        taken = 0
        for j in sorted(pdir.glob("se*.jpg")):
            sn = slice_num(j.name)
            if sn is None or not (SLICE_MIN <= sn <= SLICE_MAX):
                continue  # skip se000 (scout), se020+ (ekor), dan non-se*.jpg
            new_name = f"rs_{pid}_se{sn:03d}.jpg"
            shutil.copy2(j, img_out / new_name)
            rows.append({"filename": new_name, "label": 0, "source": "RS_local",
                         "patient_anon": pid, "original_slice": j.name})
            taken += 1
            n_normal += 1
        print(f"  {pdir.name:30s} -> {taken} slice Normal (anon: {pid})")

    # ---------------- simpan labels.csv ----------------
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "label", "source",
                                          "patient_anon", "original_slice"])
        w.writeheader()
        w.writerows(rows)

    print("\n" + "=" * 55)
    print("SELESAI!")
    print(f"  Total ICH    : {n_ich} slice (dari {len(ich_patients)} pasien)")
    print(f"  Total Normal : {n_normal} slice (dari {len(normal_folders)} pasien)")
    print(f"  Total        : {n_ich + n_normal} citra")
    print(f"  Gambar di    : {img_out}")
    print(f"  Label di     : {out / 'labels.csv'}")
    print("=" * 55)
    if n_ich + n_normal > 0:
        ratio = n_normal / max(n_ich, 1)
        print(f"\n  Rasio Normal:ICH = {ratio:.1f} : 1")
        if ratio > 3:
            print("  CATATAN: data timpang (normal jauh lebih banyak). Saat evaluasi,")
            print("  laporkan SENSITIVITY & SPECIFICITY terpisah, bukan akurasi total.")
    print("\n  Semua nama file ANONIM (tanpa nama pasien). Aman untuk dipakai.")


if __name__ == "__main__":
    main()