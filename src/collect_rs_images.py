r"""
collect_rs_images.py - Kumpulkan gambar dari folder RS berantakan
(Patient-XXX/Study-.../Series-XXX/img-<series>-<slice>.jpg) ke SATU folder rapi.

AMAN: hanya MENYALIN (copy), tidak pernah memindah/menghapus file asli.

Nama file berformat  img-<SERIES>-<SLICE>.jpg  (mis. img-00002-00017.jpg).
Filter khusus:
  --series 2            -> hanya Series-002 (angka pertama = 2)
  --slice_min 1 --slice_max 35  -> hanya slice 1..35 (angka kedua)

Dua mode:
  scan (default) -> jelajah + laporkan (termasuk RINCIAN PER-SERIES). Tidak menyalin.
  copy           -> salin ke folder tujuan + manifest CSV.

Contoh untuk kebutuhanmu (Series-002, slice 1-35):

  # 1) lihat berapa yang cocok:
  py src/collect_rs_images.py --root "F:\RSISM" --mode scan --series 2 --slice_min 1 --slice_max 35

  # 2) salin SEMUA yang cocok:
  py src/collect_rs_images.py --root "F:\RSISM" --out "F:\RS_TEST\images" --mode copy --series 2 --slice_min 1 --slice_max 35

  # 2b) batasi 3000, tersebar merata antar-pasien (bagus untuk test set):
  py src/collect_rs_images.py --root "F:\RSISM" --out "F:\RS_TEST\images" --mode copy --series 2 --slice_min 1 --slice_max 35 --max 3000

  # scan TANPA filter dulu untuk lihat semua series yang ada:
  py src/collect_rs_images.py --root "F:\RSISM" --mode scan
"""

import argparse
import csv
import re
import shutil
from collections import defaultdict
from pathlib import Path

IMG_RE = re.compile(r"img-(\d+)-(\d+)", re.IGNORECASE)


def parse_img_nums(name):
    """img-00002-00017.jpg -> (2, 17). None kalau tak cocok format."""
    m = IMG_RE.search(name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def gather(root, exts, include, exclude, min_kb, series, slice_min, slice_max):
    items = []
    skipped_small = 0
    use_numfilter = series is not None or slice_min is not None or slice_max is not None
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in exts:
            continue
        name = p.name.lower()
        if include and include.lower() not in name:
            continue
        if exclude and exclude.lower() in name:
            continue
        if use_numfilter:
            nums = parse_img_nums(p.name)
            if nums is None:
                continue
            s, sl = nums
            if series is not None and s != series:
                continue
            if slice_min is not None and sl < slice_min:
                continue
            if slice_max is not None and sl > slice_max:
                continue
        if min_kb and p.stat().st_size < min_kb * 1024:
            skipped_small += 1
            continue
        rel = p.relative_to(root)
        patient = rel.parts[0] if len(rel.parts) > 1 else "(root)"
        items.append((p, patient, rel))
    return items, skipped_small


def human_kb(n):
    return f"{n / 1024:.0f} KB"


def series_breakdown(items):
    """Rincian per nomor series (dari nama file img-<series>-<slice>)."""
    per_series_count = defaultdict(int)
    per_series_slices = defaultdict(list)
    matched = 0
    for p, _, _ in items:
        nums = parse_img_nums(p.name)
        if nums is None:
            continue
        matched += 1
        s, sl = nums
        per_series_count[s] += 1
        per_series_slices[s].append(sl)
    return per_series_count, per_series_slices, matched


def do_scan(items, skipped_small, root):
    if not items:
        print("\n⚠️  TIDAK ada gambar dengan filter saat ini. Cek --ext / --series / --slice_*.")
        return
    by_patient = defaultdict(int)
    by_ext = defaultdict(int)
    sizes = []
    for p, patient, rel in items:
        by_patient[patient] += 1
        by_ext[p.suffix.lower()] += 1
        sizes.append(p.stat().st_size)
    sizes.sort()

    print("\n" + "=" * 70)
    print(f"  HASIL SCAN  (root: {root})")
    print("=" * 70)
    print(f"  Total gambar (setelah filter) : {len(items)}")
    print(f"  Jumlah pasien (folder)        : {len(by_patient)}")
    print(f"  Ekstensi                      : " +
          ", ".join(f"{k}={v}" for k, v in sorted(by_ext.items())))
    if skipped_small:
        print(f"  Dilewati (terlalu kecil)      : {skipped_small}")
    print(f"  Ukuran file                   : min {human_kb(sizes[0])}, "
          f"median {human_kb(sizes[len(sizes)//2])}, max {human_kb(sizes[-1])}")

    # rincian per-series (sangat membantu untuk verifikasi)
    cnt, sl, matched = series_breakdown(items)
    if matched:
        print("-" * 70)
        print("  RINCIAN PER-SERIES (dari nama file img-<series>-<slice>):")
        print(f"    {'series':>7} | {'jumlah':>8} | {'slice min-max':>15} | rata2 slice/pasien")
        npat = max(len(by_patient), 1)
        for s in sorted(cnt.keys()):
            slices = sl[s]
            print(f"    {s:>7} | {cnt[s]:>8} | {min(slices):>6}-{max(slices):<6} |"
                  f" ~{cnt[s]/npat:.1f}")
        print("    (Pakai angka 'series' yang benar untuk --series; cek slice min-max.)")

    print("-" * 70)
    print("  Gambar per pasien (8 teratas):")
    for patient, c in sorted(by_patient.items(), key=lambda x: -x[1])[:8]:
        print(f"    {c:>5}  {patient}")
    if len(by_patient) > 8:
        print(f"    ... dan {len(by_patient) - 8} pasien lainnya")
    print("-" * 70)
    print("  Contoh path (5):")
    for p, patient, rel in items[:5]:
        print(f"    {rel}")
    print("=" * 70)
    print("  Kalau cocok, ulangi dengan --mode copy --out <folder> (filter yang sama).")
    if len(items) > 3000:
        print(f"  Total {len(items)} > 3000 → tambah --max 3000 kalau mau dibatasi.")
    print("=" * 70)


def round_robin_select(items, max_n):
    by_patient = defaultdict(list)
    for it in items:
        by_patient[it[1]].append(it)
    for k in by_patient:
        by_patient[k].sort(key=lambda x: str(x[2]))
    patients = sorted(by_patient.keys())
    selected, idx = [], 0
    while len(selected) < max_n:
        progressed = False
        for pt in patients:
            if idx < len(by_patient[pt]):
                selected.append(by_patient[pt][idx])
                progressed = True
                if len(selected) >= max_n:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def sanitize(relpath):
    s = str(relpath)
    for ch in ["/", "\\", " ", ":", "(", ")", "[", "]", ",", "#", "."]:
        s = s.replace(ch, "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def do_copy(items, out_dir, max_n):
    if not items:
        print("\n⚠️  Tidak ada gambar untuk disalin (cek filter).")
        return
    if max_n and len(items) > max_n:
        chosen = round_robin_select(items, max_n)
        print(f"\nMembatasi {len(items)} → {len(chosen)} gambar (tersebar antar-pasien).")
    else:
        chosen = list(items)
        print(f"\nMenyalin SEMUA {len(chosen)} gambar.")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir.parent / "manifest_rs.csv"
    rows = []
    for i, (p, patient, rel) in enumerate(chosen, start=1):
        base = sanitize(rel.with_suffix(""))
        if len(base) > 120:
            base = base[-120:]
        new_name = f"{i:05d}__{base}{p.suffix.lower()}"
        shutil.copy2(p, out_dir / new_name)
        rows.append({"new_filename": new_name, "patient": patient,
                     "original_path": str(p), "label": ""})
        if i % 500 == 0:
            print(f"  ...{i} tersalin")

    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["new_filename", "patient", "original_path", "label"])
        w.writeheader()
        w.writerows(rows)

    print("\n" + "=" * 70)
    print(f"  SELESAI: {len(rows)} gambar disalin ke")
    print(f"    {out_dir}")
    print(f"  Manifest (kolom 'label' kosong untuk diisi ICH/Normal):")
    print(f"    {manifest}")
    print("=" * 70)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out")
    ap.add_argument("--mode", choices=["scan", "copy"], default="scan")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--ext", default="png,jpg,jpeg")
    ap.add_argument("--include", default="")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--min_kb", type=int, default=0)
    ap.add_argument("--series", type=int, default=None, help="Nomor series (angka pertama di img-<series>-<slice>).")
    ap.add_argument("--slice_min", type=int, default=None, help="Slice minimum (angka kedua).")
    ap.add_argument("--slice_max", type=int, default=None, help="Slice maksimum (angka kedua).")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"❌ Folder tidak ditemukan: {root}")
        return
    exts = {("." + e.strip().lower().lstrip(".")) for e in args.ext.split(",") if e.strip()}

    filt = []
    if args.series is not None:
        filt.append(f"series={args.series}")
    if args.slice_min is not None or args.slice_max is not None:
        filt.append(f"slice {args.slice_min or '?'}..{args.slice_max or '?'}")
    if args.include:
        filt.append(f"include='{args.include}'")
    if args.exclude:
        filt.append(f"exclude='{args.exclude}'")
    if args.min_kb:
        filt.append(f"min {args.min_kb}KB")
    print(f"Menjelajah: {root}")
    print(f"Filter: ext={sorted(exts)}" + (" | " + ", ".join(filt) if filt else " | (tanpa filter tambahan)"))

    items, skipped = gather(root, exts, args.include, args.exclude, args.min_kb,
                            args.series, args.slice_min, args.slice_max)

    if args.mode == "scan":
        do_scan(items, skipped, root)
    else:
        if not args.out:
            print("❌ --mode copy butuh --out <folder tujuan>.")
            return
        do_copy(items, Path(args.out), args.max)


if __name__ == "__main__":
    main()