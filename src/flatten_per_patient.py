r"""
flatten_per_patient.py - Untuk tiap folder PASIEN di dalam root (mis. F:\RSISM),
kumpulkan semua foto .jpg dari subfolder-nya (Study/Series/...) lalu buat folder
BARU bernama sama dengan pasien itu, berisi HANYA foto .jpg tersebut (diratakan).

Struktur asal:
  F:\RSISM\Patient-XXX\Study-...\Series-001\img-00001-00001.jpg
Struktur hasil:
  <out>\Patient-XXX\img-00001-00001.jpg
  <out>\Patient-XXX\img-00002-00001.jpg   (semua .jpg pasien itu jadi satu folder)

AMAN: hanya MENYALIN. File asli tidak diubah.

Contoh:
  # 1) lihat dulu (tidak menyalin) - berapa pasien & foto:
  py src/flatten_per_patient.py --root "F:\RSISM" --mode scan

  # 2) buat folder per pasien berisi foto .jpg:
  py src/flatten_per_patient.py --root "F:\RSISM" --out "F:\RSISM_per_pasien" --mode copy

  # opsi filter (kalau mau Series-002 slice 1-35 saja):
  #   --series 2 --slice_min 1 --slice_max 35
"""
import argparse
import re
import shutil
from pathlib import Path

IMG_RE = re.compile(r"img-(\d+)-(\d+)", re.IGNORECASE)


def parse_nums(name):
    m = IMG_RE.search(name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def passes(name, series, smin, smax):
    if series is None and smin is None and smax is None:
        return True
    nums = parse_nums(name)
    if nums is None:
        return False
    s, sl = nums
    if series is not None and s != series:
        return False
    if smin is not None and sl < smin:
        return False
    if smax is not None and sl > smax:
        return False
    return True


def safe_folder(name):
    for ch in '\\/:*?"<>|':
        name = name.replace(ch, "_")
    return name.rstrip(". ")  # Windows tak boleh akhiran titik/spasi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Folder utama berisi folder-folder pasien.")
    ap.add_argument("--out", default=None, help="Folder keluaran (default: <root>_per_pasien).")
    ap.add_argument("--mode", choices=["scan", "copy"], default="scan")
    ap.add_argument("--ext", default="jpg", help="Ekstensi foto (default jpg).")
    ap.add_argument("--series", type=int, default=None)
    ap.add_argument("--slice_min", type=int, default=None)
    ap.add_argument("--slice_max", type=int, default=None)
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"❌ Folder tidak ditemukan: {root}")
        return
    exts = {("." + e.strip().lower().lstrip(".")) for e in args.ext.split(",") if e.strip()}
    out_root = Path(args.out) if args.out else root.parent / (root.name + "_per_pasien")

    patient_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if not patient_dirs:
        print("⚠️  Tidak ada folder pasien di root.")
        return

    filt_on = args.series is not None or args.slice_min is not None or args.slice_max is not None
    print(f"Root   : {root}  ({len(patient_dirs)} folder pasien)")
    if args.mode == "copy":
        print(f"Output : {out_root}")
    if filt_on:
        print(f"Filter : series={args.series}, slice {args.slice_min}..{args.slice_max}")
    print("-" * 62)

    total_imgs, total_copied, empty = 0, 0, 0
    for i, pdir in enumerate(patient_dirs, 1):
        jpgs = [p for p in pdir.rglob("*")
                if p.is_file() and p.suffix.lower() in exts and passes(p.name, args.series, args.slice_min, args.slice_max)]
        total_imgs += len(jpgs)
        if not jpgs:
            empty += 1
            continue

        if args.mode == "scan":
            if i <= 8:
                print(f"  {len(jpgs):>5} foto  <-  {pdir.name}")
        else:
            dest = out_root / safe_folder(pdir.name)
            dest.mkdir(parents=True, exist_ok=True)
            seen = {}
            for src in jpgs:
                name = src.name
                if name in seen:                       # jaga-jaga bila ada nama sama
                    seen[name] += 1
                    name = f"{src.stem}__{seen[src.name]}{src.suffix}"
                else:
                    seen[name] = 0
                shutil.copy2(src, dest / name)
                total_copied += 1
            if i % 50 == 0:
                print(f"  ...{i}/{len(patient_dirs)} pasien selesai")

    print("-" * 62)
    if args.mode == "scan":
        if len(patient_dirs) > 8:
            print(f"  ... dan {len(patient_dirs)-8} folder pasien lainnya")
        print(f"  Total foto .jpg (setelah filter): {total_imgs}")
        print(f"  Folder pasien tanpa foto        : {empty}")
        print(f"\n  Kalau cocok, jalankan --mode copy --out <folder>.")
    else:
        made = len(patient_dirs) - empty
        print(f"✅ Selesai: {made} folder pasien dibuat, {total_copied} foto disalin -> {out_root}")
        if empty:
            print(f"   ({empty} folder pasien dilewati karena tak ada foto yang cocok)")


if __name__ == "__main__":
    main()