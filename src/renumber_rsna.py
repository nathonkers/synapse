r"""
renumber_rsna.py - Nomori ulang citra RSNA jadi 0001..N sambil MEMPERTAHANKAN
label ICH/Normal (dibaca dari nama file asli: rsna_ich_... / rsna_normal_...).

Hasil:
  - nama file baru: 0001_ich.jpg, 0002_normal.jpg, ...  (label nempel di nama)
  - CSV peta: new_filename, number, label, original_filename
  - AMAN: default MENYALIN ke folder baru; file asli tidak diubah.

Contoh:
  # lihat dulu (tidak menyalin) - cek jumlah ICH vs Normal:
  py src/renumber_rsna.py --in_dir "D:\synapse\data\external_rsna\images" --mode scan

  # salin + nomori ke folder baru:
  py src/renumber_rsna.py --in_dir "D:\synapse\data\external_rsna\images" --mode copy

  # kalau mau urutan diacak (ICH & Normal tercampur):
  py src/renumber_rsna.py --in_dir "D:\synapse\data\external_rsna\images" --mode copy --shuffle
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

EXTS = {".png", ".jpg", ".jpeg"}


def label_of(name):
    n = name.lower()
    if "_ich_" in n or n.startswith("rsna_ich") or "ich" in n.split("_")[:2]:
        return "ich"
    if "_normal_" in n or n.startswith("rsna_normal") or "normal" in n.split("_")[:2]:
        return "normal"
    # fallback: cari kata utuh
    toks = n.replace(".", "_").split("_")
    if "ich" in toks:
        return "ich"
    if "normal" in toks:
        return "normal"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", default=None, help="Default: <in_dir>_numbered")
    ap.add_argument("--mode", choices=["scan", "copy"], default="scan")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--pad", type=int, default=4, help="Jumlah digit (4 -> 0001).")
    ap.add_argument("--shuffle", action="store_true", help="Acak urutan (campur ICH/Normal).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    if not in_dir.exists():
        print(f"❌ Folder tidak ditemukan: {in_dir}")
        return
    files = sorted([p for p in in_dir.iterdir() if p.suffix.lower() in EXTS])
    if not files:
        print("⚠️  Tidak ada gambar.")
        return

    # baca label
    labeled, unknown = [], []
    for p in files:
        lab = label_of(p.name)
        (labeled if lab else unknown).append((p, lab))

    n_ich = sum(1 for _, l in labeled if l == "ich")
    n_norm = sum(1 for _, l in labeled if l == "normal")
    print("=" * 60)
    print(f"  Total gambar     : {len(files)}")
    print(f"  Terbaca labelnya : {len(labeled)}  (ICH={n_ich}, Normal={n_norm})")
    print(f"  Label tak terbaca: {len(unknown)}")
    print("=" * 60)
    if unknown:
        print("  ⚠️  Contoh nama yang labelnya tak terbaca (akan DILEWATI):")
        for p, _ in unknown[:5]:
            print(f"      {p.name}")
        print()

    if args.mode == "scan":
        print("  Ini SCAN saja. Jalankan --mode copy untuk menomori.")
        if labeled:
            ex = labeled[0][0].name
            print(f"  Contoh: '{ex}'  ->  '{args.start:0{args.pad}d}_{labeled[0][1]}{labeled[0][0].suffix.lower()}'")
        return

    order = labeled[:]
    if args.shuffle:
        random.seed(args.seed)
        random.shuffle(order)

    out_dir = Path(args.out_dir) if args.out_dir else in_dir.parent / (in_dir.name + "_numbered")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir.parent / (in_dir.name + "_numbered_labels.csv")

    rows = []
    num = args.start
    for p, lab in order:
        new_name = f"{num:0{args.pad}d}_{lab}{p.suffix.lower()}"
        shutil.copy2(p, out_dir / new_name)
        rows.append({"new_filename": new_name, "number": num, "label": lab,
                     "original_filename": p.name})
        num += 1

    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["new_filename", "number", "label", "original_filename"])
        w.writeheader()
        w.writerows(rows)

    print(f"✅ Selesai: {len(rows)} gambar dinomori -> {out_dir}")
    print(f"   (ICH={n_ich}, Normal={n_norm}; nomor {args.start}..{num-1})")
    print(f"📄 CSV label: {manifest}")
    if unknown:
        print(f"⚠️  {len(unknown)} gambar dilewati (label tak terbaca) - cek manual.")


if __name__ == "__main__":
    main()