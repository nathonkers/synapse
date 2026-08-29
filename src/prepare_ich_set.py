r"""
prepare_ich_set.py - Pipeline satu-jalan untuk data pasien ICH:
  (1) RATAKAN  : ambil semua .jpg dari tiap folder pasien di dalam root -> satu folder
  (2) DE-ID    : crop kepala (head-blob) supaya PHI di margin (nama/umur/RS/tgl) hilang
  (3) NOMORI   : simpan sebagai 0001_ich.jpg, 0002_ich.jpg, ... + manifest CSV

AMAN: hanya MENYALIN + memproses ke folder BARU. File asli tidak diubah.

Contoh:
  # 1) PREVIEW 12 gambar (cek hasil de-id dengan mata):
  py src/prepare_ich_set.py --root "F:\ICHRSISM" --out "F:\ICH_RSISM" --preview 12

  # 2) proses SEMUA:
  py src/prepare_ich_set.py --root "F:\ICHRSISM" --out "F:\ICH_RSISM"

  # opsi filter (mis. Series-002 slice 1-35 saja): --series 2 --slice_min 1 --slice_max 35
"""
import argparse
import csv
import re
import shutil
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

IMG_RE = re.compile(r"img-(\d+)-(\d+)", re.IGNORECASE)


def passes(name, series, smin, smax):
    if series is None and smin is None and smax is None:
        return True
    m = IMG_RE.search(name)
    if not m:
        return False
    s, sl = int(m.group(1)), int(m.group(2))
    if series is not None and s != series:
        return False
    if smin is not None and sl < smin:
        return False
    if smax is not None and sl > smax:
        return False
    return True


def deidentify(gray, content_thresh=25, close_k=9, dilate_px=6):
    """Head-blob masking: simpan kepala, hitamkan margin (buang teks PHI)."""
    H, W = gray.shape
    content = (gray > content_thresh).astype("uint8")
    if close_k > 1:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        content = cv2.morphologyEx(content, cv2.MORPH_CLOSE, ker)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(content, connectivity=8)
    if n <= 1:
        return None, 0.0
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    head = (lab == largest).astype("uint8")
    ff = head.copy()
    m = np.zeros((H + 2, W + 2), "uint8")
    cv2.floodFill(ff, m, (0, 0), 1)
    head[ff == 0] = 1
    if dilate_px > 0:
        head = cv2.dilate(head, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px)))
    frac = float(head.mean())
    out = gray.copy()
    out[head == 0] = 0
    return out, frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Folder berisi folder-folder pasien ICH.")
    ap.add_argument("--out", default=None, help="Folder keluaran tunggal (default: <root>_ich_siap).")
    ap.add_argument("--preview", type=int, default=0, help="Proses hanya N gambar pertama (cek dulu).")
    ap.add_argument("--label", default="ich", help="Teks label di nama file (default 'ich').")
    ap.add_argument("--pad", type=int, default=4)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--ext", default="jpg")
    ap.add_argument("--series", type=int, default=None)
    ap.add_argument("--slice_min", type=int, default=None)
    ap.add_argument("--slice_max", type=int, default=None)
    ap.add_argument("--content_thresh", type=int, default=25)
    ap.add_argument("--close_k", type=int, default=9)
    ap.add_argument("--dilate", type=int, default=6)
    ap.add_argument("--min_head_frac", type=float, default=0.05)
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"❌ Folder tidak ditemukan: {root}")
        return
    exts = {("." + e.strip().lower().lstrip(".")) for e in args.ext.split(",") if e.strip()}
    out_dir = Path(args.out) if args.out else root.parent / (root.name + "_ich_siap")

    # kumpulkan semua (pasien, path) dari semua folder pasien
    items = []
    for pdir in sorted([d for d in root.iterdir() if d.is_dir()]):
        for p in sorted(pdir.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts and passes(p.name, args.series, args.slice_min, args.slice_max):
                items.append((pdir.name, p))
    # sertakan juga foto langsung di root (kalau ada)
    for p in sorted(root.glob("*")):
        if p.is_file() and p.suffix.lower() in exts and passes(p.name, args.series, args.slice_min, args.slice_max):
            items.append(("(root)", p))

    if not items:
        print("⚠️  Tidak ada foto .jpg yang cocok.")
        return
    if args.preview > 0:
        items = items[:args.preview]

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir.parent / (out_dir.name + "_manifest.csv")

    print(f"Root  : {root}")
    print(f"Output: {out_dir}")
    print(f"Akan memproses {len(items)} foto{' [PREVIEW]' if args.preview else ''} (de-id + nomori)...")
    print("-" * 62)

    rows, num, skipped = [], args.start, []
    for i, (patient, src) in enumerate(items, 1):
        try:
            gray = np.array(Image.open(src).convert("L"))
            out, frac = deidentify(gray, args.content_thresh, args.close_k, args.dilate)
            if out is None or frac < args.min_head_frac:
                skipped.append((patient, src.name, f"kepala {frac*100:.1f}%"))
                continue
            new_name = f"{num:0{args.pad}d}_{args.label}{src.suffix.lower()}"
            Image.fromarray(out).save(out_dir / new_name, quality=95)
            rows.append({"new_filename": new_name, "number": num, "label": args.label,
                         "patient": patient, "original_path": str(src)})
            num += 1
        except Exception as e:
            skipped.append((patient, src.name, f"error: {e}"))
        if i % 200 == 0:
            print(f"  ...{i}/{len(items)} diproses")

    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["new_filename", "number", "label", "patient", "original_path"])
        w.writeheader()
        w.writerows(rows)

    print("-" * 62)
    print(f"✅ Selesai: {len(rows)} foto (de-id + dinomori) -> {out_dir}")
    print(f"🔐 Manifest (berisi nama pasien - RAHASIA, simpan terpisah): {manifest}")
    if skipped:
        print(f"⚠️  {len(skipped)} dilewati (kepala tak terdeteksi) - cek manual.")
    if args.preview:
        print("\n   Ini PREVIEW. Periksa hasilnya; kalau bagus jalankan tanpa --preview.")
    print("\n🔒 Cek beberapa hasil dengan mata sebelum dipakai.")


if __name__ == "__main__":
    main()