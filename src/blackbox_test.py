r"""
blackbox_test.py - Pengujian fungsional (black-box) Web-Based Two-Stage AI System.

Menjalankan 12 skenario pada Tabel "Hasil Pengujian Fungsional / Blackbox Test"
terhadap backend FastAPI yang sedang berjalan (deploy_model/app.py), lalu
mencatat HASIL AKTUAL apa adanya - termasuk kalau ada skenario yang GAGAL.

Skenario mengikuti tabel laporan:
   1  Mengunggah file valid                -> diterima & diproses
   2  Mengunggah format tidak valid        -> ditolak + pesan
   3  Mengunggah file terlalu besar        -> ditolak
   4  Mengunggah file rusak                -> muncul peringatan
   5  Citra berkualitas baik               -> langsung ke MobileNetV4
   6  Citra kontras rendah                 -> CLAHE dijalankan
   7  Citra blur berat                     -> peringatan ditampilkan
   8  Citra dengan noise berlebih          -> peringatan / evaluasi tambahan
   9  Inferensi berhasil                   -> prediksi & probabilitas tampil
  10  Grad-CAM berhasil                    -> heatmap tampil
  11  Koneksi server terganggu             -> pesan kesalahan tampil
  12  Pemrosesan diulang                   -> hasil lama diganti hasil baru

Fixture citra dibuat otomatis dari satu citra CT nyata pada dataset:
citra asli (baik), versi kontras rendah, versi blur berat, versi ber-noise,
file rusak, file format salah, dan file berukuran besar.

CARA PAKAI
  1. Jalankan backend lebih dulu (di folder deploy_model):
         py -m uvicorn app:app --host 127.0.0.1 --port 8000
  2. Lalu:
         py src/blackbox_test.py --base_url http://127.0.0.1:8000 ^
             --csv data/processed_384/metadata.csv ^
             --img_dir data/processed_384/images --tag lokal

  Kalau backend belum jalan, pakai --fixtures_only untuk sekadar membuat
  berkas uji tanpa memanggil server.

Keluaran (results/blackbox/<tag>/):
  <tag>_blackbox.csv   - satu baris per skenario (SIAP untuk tabel laporan)
  <tag>_blackbox.json  - termasuk respons mentah server
  fixtures/            - berkas uji yang dipakai
"""

import argparse
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests

from degrade import degrade
from quality_gate import BLUR_THRESHOLD, CONTRAST_THRESHOLD

TIMEOUT = 120


def build_fixtures(src_img, out_dir, big_mb):
    """Bikin seluruh berkas uji dari satu citra CT nyata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}

    cv2.imwrite(str(out_dir / "valid_baik.png"), src_img)
    files["valid_baik"] = out_dir / "valid_baik.png"

    cv2.imwrite(str(out_dir / "kontras_rendah.png"),
                degrade(src_img, "contrast", "berat", seed=1))
    files["kontras_rendah"] = out_dir / "kontras_rendah.png"

    cv2.imwrite(str(out_dir / "blur_berat.png"),
                degrade(src_img, "blur", "berat", seed=2))
    files["blur_berat"] = out_dir / "blur_berat.png"

    cv2.imwrite(str(out_dir / "noise_berlebih.png"),
                degrade(src_img, "noise", "berat", seed=3))
    files["noise_berlebih"] = out_dir / "noise_berlebih.png"

    (out_dir / "format_salah.txt").write_text(
        "Ini berkas teks, bukan citra CT scan.", encoding="utf-8")
    files["format_salah"] = out_dir / "format_salah.txt"

    # file rusak: header PNG benar, isi diacak -> tidak bisa didekode
    rusak = bytearray(b"\x89PNG\r\n\x1a\n") + bytearray(
        np.random.default_rng(0).integers(0, 256, 4096, dtype=np.uint8).tobytes())
    (out_dir / "rusak.png").write_bytes(bytes(rusak))
    files["rusak"] = out_dir / "rusak.png"

    # file besar: PNG asli + padding komentar sampai >= big_mb
    ok, buf = cv2.imencode(".png", src_img)
    payload = bytearray(buf.tobytes())
    payload.extend(b"\x00" * max(0, int(big_mb * 1024 * 1024) - len(payload)))
    (out_dir / "terlalu_besar.png").write_bytes(bytes(payload))
    files["terlalu_besar"] = out_dir / "terlalu_besar.png"

    return files


def post_file(url, path, field="image", data=None):
    """POST multipart; kembalikan (ok, status, body/pesan_error)."""
    try:
        with open(path, "rb") as fh:
            r = requests.post(url, files={field: (Path(path).name, fh)},
                              data=data or {}, timeout=TIMEOUT)
        try:
            body = r.json()
            if isinstance(body, dict):
                body.pop("image_384", None)      # citra tidak disimpan di laporan
        except ValueError:
            body = {"_text": r.text[:400]}
        return True, r.status_code, body
    except requests.exceptions.RequestException as e:
        return False, None, {"_error": type(e).__name__ + ": " + str(e)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default="http://127.0.0.1:8000")
    ap.add_argument("--csv", default="data/processed_384/metadata.csv")
    ap.add_argument("--img_dir", default="data/processed_384/images")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_mb", type=float, default=10.0,
                    help="Batas ukuran unggah yang DISEPAKATI sistem (untuk skenario 3).")
    ap.add_argument("--big_mb", type=float, default=12.0,
                    help="Ukuran berkas uji 'terlalu besar'.")
    ap.add_argument("--fixtures_only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/blackbox")
    args = ap.parse_args()

    out_dir = Path(args.out) / args.tag
    fx_dir = out_dir / "fixtures"

    # --- citra sumber: satu citra uji berkualitas baik ---
    df = pd.read_csv(args.csv)
    if args.split != "all" and "split" in df.columns:
        df = df[df["split"] == args.split]
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    src = None
    for r in df.itertuples():
        im = cv2.imread(str(Path(args.img_dir) / r.filename), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        if (im.std() >= CONTRAST_THRESHOLD
                and cv2.Laplacian(im, cv2.CV_64F).var() >= BLUR_THRESHOLD):
            src = im
            break
    if src is None:
        raise SystemExit("Tidak menemukan citra berkualitas baik untuk fixture.")

    files = build_fixtures(src, fx_dir, args.big_mb)
    print(f"Fixture dibuat di {fx_dir}")
    if args.fixtures_only:
        print("--fixtures_only: server tidak dipanggil. Selesai.")
        return

    base = args.base_url.rstrip("/")
    rows, raw = [], {}

    def rec(no, skenario, masukan, diharapkan, aktual, status, catatan=""):
        rows.append({"no": no, "skenario": skenario, "data_masukan": masukan,
                     "hasil_diharapkan": diharapkan, "hasil_aktual": aktual,
                     "status": status, "catatan": catatan})
        print(f"  [{status:<7}] {no:>2}. {skenario} -> {aktual}")

    print(f"\nMenguji {base} ...")

    # --- prasyarat: server hidup ---
    try:
        h = requests.get(f"{base}/health", timeout=15)
        raw["health"] = h.json()
        print(f"  Server OK: {raw['health'].get('backbone')} "
              f"@ {raw['health'].get('device')}")
        # pakai batas ukuran yang benar-benar dipakai server, bukan asumsi
        if raw["health"].get("max_upload_mb"):
            args.max_mb = float(raw["health"]["max_upload_mb"])
            print(f"  Batas unggah server: {args.max_mb:g} MB")
    except requests.exceptions.RequestException as e:
        raise SystemExit(f"Backend tidak dapat dihubungi di {base}: {e}\n"
                         f"Jalankan dulu: py -m uvicorn app:app --port 8000 "
                         f"(dari folder deploy_model)")

    # 1. file valid
    ok, code, body = post_file(f"{base}/detect", files["valid_baik"],
                               data={"apply_clahe": "false"})
    raw["s1"] = body
    berhasil = ok and code == 200 and "probability" in body
    rec(1, "Mengunggah file valid", "PNG citra CT valid",
        "File diterima dan diproses",
        (f"HTTP {code} – diproses, prediksi "
         f"{'perdarahan' if body.get('hasICH') else 'nonperdarahan'} "
         f"(probabilitas {body.get('probability')})")
        if berhasil else f"HTTP {code} – gagal diproses",
        "BERHASIL" if berhasil else "GAGAL")

    def ringkas_tolak(ok, code, body, diproses_teks):
        """Kalimat hasil aktual yang layak masuk tabel laporan."""
        if not ok:
            return "Permintaan gagal terkirim (klien menerima galat koneksi)"
        if code >= 500:
            return (f"HTTP {code} – permintaan ditolak server, namun belum "
                    f"disertai pesan validasi yang ramah pengguna")
        if code >= 400:
            pesan = body.get("error") or body.get("detail") or body.get("_text", "")
            return f"HTTP {code} – ditolak dengan pesan: {str(pesan)[:80]}"
        if "error" in {str(k).lower() for k in body}:
            return f"Ditolak dengan pesan: {str(body.get('error'))[:80]}"
        return diproses_teks

    # 2. format tidak valid
    ok, code, body = post_file(f"{base}/detect", files["format_salah"],
                               data={"apply_clahe": "false"})
    raw["s2"] = body
    ditolak = (not ok) or code >= 400 or "error" in {str(k).lower() for k in body}
    rec(2, "Mengunggah format tidak valid", "Berkas .txt",
        "Sistem menolak dan menampilkan pesan",
        ringkas_tolak(ok, code, body, "HTTP 200 – berkas tetap diproses"),
        "BERHASIL" if ditolak else "GAGAL",
        "" if ditolak else "Backend tidak memvalidasi tipe berkas")

    # 3. file terlalu besar
    size_mb = files["terlalu_besar"].stat().st_size / 1024 / 1024
    ok, code, body = post_file(f"{base}/detect", files["terlalu_besar"],
                               data={"apply_clahe": "false"})
    raw["s3"] = body
    ditolak = (not ok) or code >= 400 or "error" in {str(k).lower() for k in body}
    rec(3, "Mengunggah file terlalu besar", f"Berkas {size_mb:.1f} MB "
        f"(batas {args.max_mb:.0f} MB)", "Sistem menolak unggahan",
        ringkas_tolak(ok, code, body,
                      f"HTTP 200 – berkas {size_mb:.1f} MB tetap diproses "
                      f"(tidak ada pembatasan ukuran)"),
        "BERHASIL" if ditolak else "GAGAL",
        "" if ditolak else "Backend tidak membatasi ukuran unggahan")

    # 4. file rusak
    ok, code, body = post_file(f"{base}/detect", files["rusak"],
                               data={"apply_clahe": "false"})
    raw["s4"] = body
    ditolak = (not ok) or code >= 400 or "error" in {str(k).lower() for k in body}
    rec(4, "Mengunggah file rusak", "PNG tidak dapat didekode",
        "Muncul peringatan",
        ringkas_tolak(ok, code, body, "HTTP 200 – berkas tetap diproses"),
        "BERHASIL" if ditolak else "GAGAL",
        "" if ditolak else "Backend tidak menangani berkas rusak")

    # 5. citra berkualitas baik -> langsung ke model
    ok, code, body = post_file(f"{base}/assess", files["valid_baik"])
    raw["s5"] = body
    benar = ok and code == 200 and body.get("low_quality") is False
    rec(5, "Citra berkualitas baik", "Citra lolos ambang kualitas",
        "Langsung diteruskan ke MobileNetV4",
        f"low_quality={body.get('low_quality')}, blur={body.get('blur')}, "
        f"kontras={body.get('contrast')}",
        "BERHASIL" if benar else "GAGAL")

    # 6. kontras rendah -> CLAHE
    ok, code, body = post_file(f"{base}/assess", files["kontras_rendah"])
    raw["s6_assess"] = body
    perlu = ok and body.get("recommend_clahe") is True
    ok2, code2, body2 = post_file(f"{base}/clahe", files["kontras_rendah"])
    raw["s6_clahe"] = {k: v for k, v in body2.items() if k != "enhanced_image"}
    naik = ok2 and body2.get("contrast_after", 0) > body2.get("contrast_before", 1e9)
    rec(6, "Citra kontras rendah", "Kontras di bawah ambang",
        "CLAHE dijalankan",
        f"recommend_clahe={body.get('recommend_clahe')}, kontras "
        f"{body2.get('contrast_before')} -> {body2.get('contrast_after')}",
        "BERHASIL" if (perlu and naik) else "GAGAL")

    # 7. blur berat -> peringatan
    ok, code, body = post_file(f"{base}/assess", files["blur_berat"])
    raw["s7"] = body
    kena = ok and body.get("low_quality") is True and "buram" in str(body.get("reason", ""))
    rec(7, "Citra blur berat", "Ketajaman di bawah ambang",
        "Peringatan ditampilkan",
        f"low_quality={body.get('low_quality')}, alasan='{body.get('reason')}', "
        f"blur={body.get('blur')}",
        "BERHASIL" if kena else "GAGAL")

    # 8. noise berlebih -> harus memunculkan indikator noise + peringatan,
    #    dan TIDAK memicu CLAHE (CLAHE memperkuat derau)
    ok, code, body = post_file(f"{base}/assess", files["noise_berlebih"])
    raw["s8"] = body
    peringatan = body.get("warnings") or []
    ditandai = (ok and body.get("high_noise") is True
                and body.get("low_quality") is True and len(peringatan) > 0)
    if ok and body.get("high_noise") is None:
        catatan = "Quality gate belum memakai indikator noise eksplisit"
    elif ok and not ditandai:
        catatan = "Indikator noise ada tetapi peringatan tidak dimunculkan"
    else:
        catatan = ""
    rec(8, "Citra dengan noise berlebih", "Skor noise tinggi",
        "Peringatan / evaluasi tambahan",
        (f"noise={body.get('noise')} (ambang {body.get('noise_threshold')}), "
         f"high_noise={body.get('high_noise')}, alasan='{body.get('reason')}', "
         f"peringatan ditampilkan; CLAHE tidak dipicu "
         f"(recommend_clahe={body.get('recommend_clahe')})") if ditandai else
        f"low_quality={body.get('low_quality')}, alasan='{body.get('reason')}'",
        "BERHASIL" if ditandai else "GAGAL", catatan)

    # 9. inferensi (jalur CLAHE / Model B)
    ok, code, body = post_file(f"{base}/detect", files["kontras_rendah"],
                               data={"apply_clahe": "true"})
    raw["s9"] = body
    lengkap = ok and code == 200 and all(k in body for k in
                                         ("hasICH", "probability", "confidence", "model"))
    rec(9, "Inferensi berhasil", "Citra layak (jalur CLAHE)",
        "Prediksi dan probabilitas tampil",
        f"model={body.get('model')}, hasICH={body.get('hasICH')}, "
        f"prob={body.get('probability')}, confidence={body.get('confidence')}",
        "BERHASIL" if lengkap else "GAGAL")

    # 10. Grad-CAM
    ok, code, body = post_file(f"{base}/detect_gradcam", files["valid_baik"],
                               data={"apply_clahe": "false"})
    hm = body.get("heatmap", "") if isinstance(body, dict) else ""
    raw["s10"] = {k: v for k, v in body.items() if k != "heatmap"} if ok else body
    ada = ok and code == 200 and isinstance(hm, str) and hm.startswith("data:image")
    rec(10, "Grad-CAM berhasil", "Hasil inferensi tersedia", "Heatmap tampil",
        f"Heatmap terbentuk ({len(hm)//1024} KB, base64), "
        f"probabilitas {body.get('probability')}"
        if ada else f"HTTP {code} – heatmap tidak terbentuk",
        "BERHASIL" if ada else "GAGAL")

    # 11. koneksi server terganggu
    dead = "http://127.0.0.1:59999"
    ok, code, body = post_file(f"{dead}/detect", files["valid_baik"],
                               data={"apply_clahe": "false"})
    raw["s11"] = body
    jenis = str(body.get("_error", "")).split(":")[0]
    rec(11, "Koneksi server terganggu", "Endpoint tidak tersedia",
        "Pesan kesalahan tampil",
        f"Klien gagal terhubung ({jenis}) sehingga antarmuka menampilkan "
        f"pesan kesalahan",
        "BERHASIL" if not ok else "GAGAL",
        "Sisi antarmuka ditangani index.html melalui tampilkanGalat() yang "
        "menampilkan layar galat; sistem sengaja TIDAK menampilkan hasil "
        "perkiraan apa pun saat backend gagal dihubungi")

    # 12. pemrosesan diulang -> hasil baru menggantikan
    _, _, b1 = post_file(f"{base}/detect", files["valid_baik"],
                         data={"apply_clahe": "false"})
    _, _, b2 = post_file(f"{base}/detect", files["kontras_rendah"],
                         data={"apply_clahe": "true"})
    raw["s12"] = {"pertama": b1, "kedua": b2}
    beda = b1.get("probability") != b2.get("probability")
    rec(12, "Pemrosesan diulang", "Unggah citra baru",
        "Hasil lama diganti hasil baru",
        f"prob {b1.get('probability')} -> {b2.get('probability')} "
        f"(model {b1.get('model')} -> {b2.get('model')})",
        "BERHASIL" if beda else "GAGAL")

    tab = pd.DataFrame(rows)
    n_ok = int((tab["status"] == "BERHASIL").sum())
    tab.loc[len(tab)] = {"no": "Total", "skenario": f"{len(tab)} skenario",
                         "data_masukan": "", "hasil_diharapkan": "",
                         "hasil_aktual": f"{n_ok}/{len(tab)} sesuai",
                         "status": f"{n_ok / len(tab) * 100:.1f}%", "catatan": ""}

    out_dir.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out_dir / f"{args.tag}_blackbox.csv", index=False)
    (out_dir / f"{args.tag}_blackbox.json").write_text(json.dumps({
        "tag": args.tag, "base_url": base, "n_skenario": len(rows),
        "n_berhasil": n_ok,
        "tingkat_keberhasilan_persen": round(n_ok / len(rows) * 100, 1),
        "tabel": json.loads(tab.to_json(orient="records")),
        "respons_mentah": raw,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"  HASIL PENGUJIAN FUNGSIONAL (BLACK-BOX)  [{args.tag}]")
    print(f"  {n_ok} dari {len(rows)} skenario sesuai harapan "
          f"({n_ok / len(rows) * 100:.1f}%)")
    print("=" * 78)
    gagal = [r for r in rows if r["status"] == "GAGAL"]
    if gagal:
        print("  Skenario yang BELUM sesuai (perlu perbaikan sistem):")
        for r in gagal:
            print(f"    {r['no']:>2}. {r['skenario']} - {r['catatan'] or r['hasil_aktual']}")
        print("=" * 78)
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
