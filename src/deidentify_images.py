r"""
deidentify_images.py - Hapus PHI (nama/umur/RM/RS/tanggal) yang "terbakar" di
citra CT secara BATCH, dengan masking-kepala.

CARA KERJA: teks PHI ada di margin hitam DI LUAR kepala. Script mendeteksi
blob kepala (komponen terhubung terbesar dari area terang), mengisi lubang
dalamnya (ventrikel/CSF tetap utuh), lalu MENGHITAMKAN semua di luar kepala.
-> seluruh teks margin (nama, umur, no. RM, nama RS, tanggal/jam) hilang,
   sementara otak & tengkorak TIDAK tersentuh.

AMAN: menulis ke folder BARU (default <in_dir>_deid). File asli tidak diubah.

Pemakaian:
  # 1) PREVIEW 12 gambar dulu (buat dilihat mata):
  py src/deidentify_images.py --in_dir "F:\RS_TEST\images" --preview 12

  # 2) Proses SEMUA:
  py src/deidentify_images.py --in_dir "F:\RS_TEST\images"

  # output default: F:\RS_TEST\images_deid  (atau pakai --out_dir)

Catatan jujur: anotasi teknis "5 mm" (ketebalan slice) kadang menempel di tepi
otak dan ikut terpertahankan. Itu BUKAN data sensitif (bukan identitas pasien);
menghapusnya berisiko memotong piksel otak, jadi sengaja dibiarkan.
"""
import argparse
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

EXTS = {".png", ".jpg", ".jpeg"}


def deidentify(gray, content_thresh=25, close_k=9, dilate_px=6):
    """Kembalikan (citra_terdeid, fraksi_kepala). None jika kepala tak terdeteksi."""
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
    # isi lubang dalam kepala (floodfill background dari sudut)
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
    ap.add_argument("--in_dir", required=True, help="Folder citra yang akan di-de-identifikasi.")
    ap.add_argument("--out_dir", default=None, help="Folder output (default: <in_dir>_deid).")
    ap.add_argument("--preview", type=int, default=0, help="Hanya proses N gambar pertama (untuk dicek).")
    ap.add_argument("--content_thresh", type=int, default=25)
    ap.add_argument("--close_k", type=int, default=9)
    ap.add_argument("--dilate", type=int, default=6)
    ap.add_argument("--min_head_frac", type=float, default=0.05,
                    help="Lewati jika kepala < fraksi ini (kemungkinan deteksi gagal).")
    ap.add_argument("--overwrite", action="store_true", help="Timpa file output jika sudah ada.")
    ap.add_argument("--anonymize", action="store_true",
                    help="Ganti nama file ke ID anonim (rs_NNNNN.jpg) + simpan peta nama privat.")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    if not in_dir.exists():
        print(f"❌ Folder tidak ditemukan: {in_dir}")
        return
    out_dir = Path(args.out_dir) if args.out_dir else in_dir.parent / (in_dir.name + "_deid")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in in_dir.iterdir() if p.suffix.lower() in EXTS])
    if args.preview > 0:
        files = files[:args.preview]
    if not files:
        print("⚠️  Tidak ada gambar di folder input.")
        return

    print(f"Input : {in_dir}  ({len(files)} gambar diproses{' [PREVIEW]' if args.preview else ''})")
    print(f"Output: {out_dir}")
    print("-" * 60)

    done, skipped, namemap = 0, [], []
    for i, p in enumerate(files, 1):
        if args.anonymize:
            lead = p.stem.split("__")[0]
            out_name = f"rs_{lead}.jpg" if lead.isdigit() else f"rs_{i:05d}.jpg"
        else:
            out_name = p.name
        dst = out_dir / out_name
        if dst.exists() and not args.overwrite:
            done += 1
            continue
        try:
            gray = np.array(Image.open(p).convert("L"))
            out, frac = deidentify(gray, args.content_thresh, args.close_k, args.dilate)
            if out is None or frac < args.min_head_frac:
                skipped.append((p.name, f"kepala {frac*100:.1f}% < {args.min_head_frac*100:.0f}%"))
                continue
            Image.fromarray(out).save(dst, quality=95)
            if args.anonymize:
                namemap.append((out_name, p.name))
            done += 1
        except Exception as e:
            skipped.append((p.name, f"error: {e}"))
        if i % 200 == 0:
            print(f"  ...{i}/{len(files)} diproses")

    print("-" * 60)
    print(f"✅ Selesai: {done} gambar de-identifikasi tersimpan di {out_dir}")
    if args.anonymize and namemap:
        import csv as _csv
        mapfile = out_dir.parent / (in_dir.name + "_deid_namemap.csv")
        with open(mapfile, "w", newline="", encoding="utf-8") as f:
            w = _csv.writer(f)
            w.writerow(["deid_filename", "original_filename"])
            w.writerows(namemap)
        print(f"🔐 Peta nama (RAHASIA — simpan terpisah, JANGAN ikut disebar): {mapfile}")
    if skipped:
        print(f"⚠️  {len(skipped)} dilewati (kepala tak terdeteksi — cek manual):")
        for name, why in skipped[:15]:
            print(f"    - {name}  ({why})")
        if len(skipped) > 15:
            print(f"    ... dan {len(skipped)-15} lainnya")
        # tulis daftar yang dilewati
        log = out_dir.parent / (in_dir.name + "_deid_skipped.txt")
        log.write_text("\n".join(f"{n}\t{w}" for n, w in skipped), encoding="utf-8")
        print(f"    daftar lengkap: {log}")
    print("\n🔒 Periksa beberapa hasil dengan mata sebelum dipakai/disebar.")


if __name__ == "__main__":
    main()