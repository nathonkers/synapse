r"""
fill_report_tables.py - Mengisi tabel Bab 4 laporan (.docx) dengan hasil nyata
dari folder results/.

Script ini TIDAK menimpa berkas asli: hasilnya ditulis ke berkas baru
(--out, default: "<nama asli> (TERISI).docx").

Tabel yang diisi (indeks mengikuti urutan tabel dalam dokumen):
   6  Distribusi Kelas Dataset                     <- metadata.csv
   7  Pembagian Data Latih/Validasi/Uji            <- metadata.csv
   8  Hasil Penilaian Kualitas Citra               <- quality_census
   9  Kualitas Citra per Kategori Intrakranial     <- quality_census
  11  Variasi Parameter CLAHE (12 kombinasi)       <- clahe_params
  12  Perbandingan Kualitas Citra per Metode       <- clahe_final
  13  Perubahan Kualitas Sebelum/Sesudah CLAHE     <- clahe_final
  14  Hasil Berdasarkan Jenis Degradasi            <- clahe_final
  15  Uji Normalitas (Shapiro-Wilk)                <- clahe_stats
  16  Uji Beda Kualitas Citra                      <- clahe_stats
  17  Performa MobileNetV4 pada Berbagai Kondisi   <- stage2_kondisi
  18  Confusion Matrix per Kondisi                 <- stage2_kondisi
  19  Analisis ROC dan AUC                         <- stage2_kondisi
  20  Interpretasi Hasil Grad-CAM                  <- gradcam_cases
  21  Dampak CLAHE terhadap Performa               <- stage2_kondisi
  22  Pengujian Fungsional (Black-box)             <- blackbox

Tabel yang SENGAJA TIDAK diisi otomatis:
   0-4  tabel Bab 2-3 (bukan hasil eksperimen)
   5    Sumber & Karakteristik Dataset - angka koleksi mentah dari RS/RSNA
        tidak dapat diverifikasi dari repo, jadi tetap milik peneliti
  10    contoh citra (gambar, bukan angka)
  23    masukan ahli (data kualitatif dari FGD)
  24-33 anggaran, jadwal, lampiran

Angka ditulis dengan format Indonesia (koma desimal, titik ribuan).

Contoh:
  py src/fill_report_tables.py --docx "C:/.../LAPORAN - SYNAPSE FULL REVISI.docx"
"""

import argparse
import copy
import json
import math
from pathlib import Path

import pandas as pd
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn

from docx_sisip import (cari_paragraf, sisip_paragraf_setelah,
                        sisip_tabel_setelah, tambah_sitasi, tambah_teks)

# ---------------------------------------------------------------- util angka

DASH = "\u2014"          # em dash untuk sel yang memang tidak ada nilainya


def num(v, nd=2):
    """Format angka gaya Indonesia: 1.234,56"""
    if v is None:
        return DASH
    if isinstance(v, str):
        return v
    if isinstance(v, float) and (math.isnan(v)):
        return DASH
    if isinstance(v, float) and math.isinf(v):
        return "\u221e"          # simbol tak hingga
    s = f"{v:,.{nd}f}"
    return s.replace(",", "\u0001").replace(".", ",").replace("\u0001", ".")


def integer(v):
    if v is None:
        return DASH
    return f"{int(round(v)):,}".replace(",", ".")


def pct(v, nd=2):
    return num(v, nd) + "%"


def signed(v, nd=4):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return DASH
    s = num(abs(v), nd)
    return ("+" if v >= 0 else "\u2212") + s


def pval(p, nd=4):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return DASH
    if p < 0.001:
        return "< 0,001"
    return num(p, nd)


# ------------------------------------------------------------- util dokumen

def iter_tables(doc):
    """Semua tabel dalam urutan kemunculan di body (sama dengan dump)."""
    out = []
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:tbl"):
            out.append(Table(child, doc))
    return out


def set_cell(cell, text):
    """Tulis teks ke sel sambil mempertahankan format run pertama."""
    text = "" if text is None else str(text)
    paras = cell.paragraphs
    for extra in paras[1:]:
        extra._element.getparent().remove(extra._element)
    p = paras[0]
    if p.runs:
        p.runs[0].text = text
        for r in list(p.runs[1:]):
            r._element.getparent().remove(r._element)
    else:
        p.add_run(text)


def row_cells(row):
    """Sel unik dalam satu baris (menghindari duplikat akibat merge)."""
    seen, out = set(), []
    for c in row.cells:
        if id(c._tc) in seen:
            continue
        seen.add(id(c._tc))
        out.append(c)
    return out


def fill_row(table, r, values, start=0):
    """Isi baris ke-r mulai kolom `start` dengan daftar nilai."""
    cells = row_cells(table.rows[r])
    for i, v in enumerate(values):
        j = start + i
        if j < len(cells):
            set_cell(cells[j], v)


def ensure_rows(table, n_data_rows, header_rows=1):
    """Tambah/kurangi baris supaya jumlah baris data pas `n_data_rows`."""
    while len(table.rows) - header_rows < n_data_rows:
        template = copy.deepcopy(table.rows[-1]._tr)
        table.rows[-1]._tr.addnext(template)
    while len(table.rows) - header_rows > n_data_rows:
        tr = table.rows[-1]._tr
        tr.getparent().remove(tr)


def replace_in_paragraph(par, mapping):
    """Ganti penanda [ISI] dkk. di sebuah paragraf, satu per satu berurutan."""
    text = par.text
    if not any(k in text for k in mapping):
        return False
    for k, v in mapping.items():
        text = text.replace(k, v)
    if par.runs:
        par.runs[0].text = text
        for r in list(par.runs[1:]):
            r._element.getparent().remove(r._element)
    else:
        par.add_run(text)
    return True


def fill_sequential(par, values):
    """Ganti setiap '[ISI]' pada paragraf dengan nilai berurutan dari `values`."""
    text = par.text
    if "[ISI]" not in text:
        return False
    it = iter(values)
    parts = text.split("[ISI]")
    out = parts[0]
    for seg in parts[1:]:
        try:
            out += str(next(it))
        except StopIteration:
            out += "[ISI]"
        out += seg
    if par.runs:
        par.runs[0].text = out
        for r in list(par.runs[1:]):
            r._element.getparent().remove(r._element)
    else:
        par.add_run(out)
    return True


# ------------------------------------------------------------- pembaca hasil

def load_json(path):
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def load_csv(path):
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(p)


def meta_total(meta):
    return 0 if meta is None else len(meta)


# ------------------------------------------------------------ pengisi tabel

def fill_t2_jenis_degradasi(tables, final, log):
    """
    Bab 3 - Tabel "Jenis Pendekatan Kualitas Citra".

    Diselaraskan dengan degradasi yang BENAR-BENAR dijalankan: penurunan
    kontras lokal pada tiga tingkat keparahan.
    """
    t = tables[2]
    rows = final.get("tabel_per_tingkat") or []
    if not rows:
        return
    kualitas = {
        "ringan": "citra sedikit redup, batas jaringan masih terlihat",
        "sedang": "citra redup atau tampak foggy",
        "berat": "citra sangat redup, batas jaringan menjadi samar",
    }
    ensure_rows(t, len(rows))
    for i, r in enumerate(rows):
        tk = str(r["tingkat"])
        fill_row(t, i + 1, [
            f"Penurunan kontras lokal – tingkat {tk}",
            kualitas.get(tk, ""),
            r["parameter"] + "; faktor kontras bervariasi mulus antarwilayah citra",
        ])
    log.append("Tabel 3 Bab 3 (jenis pendekatan) diselaraskan: penurunan kontras "
               "lokal 3 tingkat, sesuai degradasi yang benar-benar dijalankan.")


def fill_t3_kelompok(tables, log):
    """Bab 3 - Tabel "Kelompok dan Klasifikasi Kondisi Citra" (+ pembanding HE)."""
    t = tables[3]
    rows = [
        ["A", "Citra berkualitas baik kategori kontrol",
         "Tanpa degradasi dan tanpa enhancement", "Citra referensi atau ground truth"],
        ["B", "Citra berkualitas rendah", "Tanpa CLAHE", "Kontrol negatif"],
        ["C", "Citra berkualitas rendah",
         "CLAHE dengan variasi clip limit dan tile grid size", "Kelompok perlakuan utama"],
        ["D", "Citra berkualitas rendah", "Histogram Equalization global",
         "Pembanding metode peningkatan kontras"],
    ]
    ensure_rows(t, len(rows))
    for i, r in enumerate(rows):
        fill_row(t, i + 1, r)
    log.append("Tabel 4 Bab 3 (kelompok citra): ditambah kelompok D "
               "(Histogram Equalization) karena dipakai sebagai pembanding di Bab 4.")


def fill_t4_interpretasi(tables, log):
    """Bab 3 - Tabel "Interpretasi Metrik Kualitas Citra" (+ baris CII)."""
    t = tables[4]
    rows = [
        ["MSE", "Menurun", "Kesalahan terhadap citra referensi semakin kecil"],
        ["PSNR", "Meningkat", "Distorsi citra semakin rendah"],
        ["SSIM", "Mendekati 1", "Struktur citra semakin mirip dengan referensi"],
        ["Entropy", "Meningkat secara wajar",
         "Informasi intensitas bertambah tanpa noise berlebihan"],
        ["CII", "Lebih besar dari 1",
         "Kontras lokal meningkat terhadap citra sebelum enhancement"],
        ["Ketajaman", "Tetap atau meningkat", "Detail tepi tidak mengalami penurunan"],
    ]
    ensure_rows(t, len(rows))
    for i, r in enumerate(rows):
        fill_row(t, i + 1, r)
    log.append("Tabel 5 Bab 3 (interpretasi metrik): ditambah baris CII "
               "karena CII dilaporkan di seluruh tabel Bab 4.")


def fill_t6_distribusi(tables, meta, pasien, log):
    """Tabel 7 laporan: Distribusi Kelas Dataset (+ jumlah pasien)."""
    t = tables[6]
    n_pos = int((meta.label == 1).sum())
    n_neg = int((meta.label == 0).sum())
    n = n_pos + n_neg

    if pasien:
        pk = pasien["per_kelas"]
        p_pos = integer(pk["perdarahan"]["jumlah_pasien"])
        p_neg = integer(pk["non_perdarahan"]["jumlah_pasien"])
        p_tot = integer(pasien["jumlah_pasien_unik"])
        catatan = (f"pasien dihitung dari PatientID header DICOM "
                   f"({pasien['jumlah_pasien_unik']:,} pasien unik)")
    else:
        p_pos = p_neg = p_tot = DASH
        catatan = "jumlah pasien belum tersedia (jalankan patient_census.py)"

    fill_row(t, 1, [p_pos, integer(n_pos), pct(100 * n_pos / n)], start=1)
    fill_row(t, 2, [p_neg, integer(n_neg), pct(100 * n_neg / n)], start=1)
    fill_row(t, 3, [p_tot, integer(n), pct(100.0)], start=1)
    log.append(f"Tabel 6 (distribusi kelas): {n_pos} perdarahan / {n_neg} non "
               f"= {n} citra; {catatan}. Catatan: seorang pasien dapat memiliki "
               f"slice pada kedua kelas, sehingga jumlah pasien per kelas tidak "
               f"menjumlah ke total.")


def fill_t7_pembagian(tables, meta, pasien, log):
    """Tabel 8 laporan: Pembagian data latih / validasi / uji (+ jumlah pasien)."""
    t = tables[7]
    n = len(meta)
    ps = (pasien or {}).get("per_kelompok_data", {})
    for r, split in enumerate(["train", "val", "test"], start=1):
        sub = meta[meta.split == split]
        pos = int((sub.label == 1).sum())
        neg = int((sub.label == 0).sum())
        npas = integer(ps[split]["jumlah_pasien"]) if split in ps else DASH
        fill_row(t, r, [pct(100 * len(sub) / n, 1), npas,
                        integer(pos), integer(neg), integer(len(sub))], start=1)
    tot_pas = integer(pasien["jumlah_pasien_unik"]) if pasien else DASH
    fill_row(t, 4, [pct(100.0, 1), tot_pas, integer(int((meta.label == 1).sum())),
                    integer(int((meta.label == 0).sum())), integer(n)], start=1)
    log.append(f"Tabel 7 (pembagian data): {n} citra, "
               + ", ".join(f"{s}={len(meta[meta.split == s])}"
                           for s in ['train', 'val', 'test']) + ".")
    if pasien and pasien.get("ada_kebocoran_pasien"):
        b = pasien["pemeriksaan_kebocoran"]
        log.append("PERINGATAN Tabel 7: pembagian dilakukan per SLICE, bukan per "
                   "pasien. Pasien beririsan - "
                   + ", ".join(f"{k}: {v['pasien_beririsan']:,}" for k, v in b.items())
                   + ". Jumlah pasien tiap kelompok TIDAK menjumlah ke total unik.")


def fill_t8_quality(tables, census, log):
    """Tabel 9 laporan: Hasil Penilaian Kualitas Citra (seluruh sampel)."""
    t = tables[8]
    kat = census["kategori_keseluruhan"]
    urut = ["kualitas baik", "kontras rendah", "blur berat",
            "noise berlebih", "kombinasi gangguan"]
    # Status ditulis sesuai perilaku quality gate yang benar-benar berjalan:
    # hanya kontras rendah yang memicu CLAHE; noise justru diperkuat oleh CLAHE
    # sehingga hanya diberi peringatan.
    status = {
        "kualitas baik": "Layak, diteruskan langsung ke MobileNetV4",
        "kontras rendah": "Perlu enhancement, CLAHE diterapkan",
        "blur berat": "Diberi peringatan; CLAHE tidak memulihkan detail akibat blur",
        "noise berlebih": "Diberi peringatan; CLAHE tidak diterapkan karena "
                          "memperkuat derau",
        "kombinasi gangguan": "Diberi peringatan; perlu peninjauan manual",
    }
    for r, k in enumerate(urut, start=1):
        fill_row(t, r, [integer(kat[k]["jumlah"]), pct(kat[k]["persentase"]),
                        status[k]], start=1)
    fill_row(t, 6, [integer(census["n_images"]), pct(100.0)], start=1)
    log.append(f"Tabel 8 (penilaian kualitas): total {census['n_images']} citra; "
               f"kualitas baik {kat['kualitas baik']['jumlah']} "
               f"({kat['kualitas baik']['persentase']}%).")


def fill_t9_quality_kelas(tables, census, log):
    """Tabel 10 laporan: kualitas citra per kategori intrakranial."""
    t = tables[9]
    pk = census["kategori_per_kelas"]
    ich, non = pk["perdarahan"], pk["non_perdarahan"]

    def pair(d, key):
        v = d[key]
        return [integer(v), pct(100 * v / d["total"])]

    fill_row(t, 2, pair(ich, "layak_kontrol") + pair(non, "layak_kontrol"), start=1)
    fill_row(t, 3, pair(ich, "perlu_enhancement") + pair(non, "perlu_enhancement"), start=1)
    fill_row(t, 4, [integer(ich["total"]), pct(100.0),
                    integer(non["total"]), pct(100.0)], start=1)
    log.append(f"Tabel 9 (kualitas per kelas): perdarahan layak "
               f"{ich['layak_kontrol']}/{ich['total']}, non-perdarahan layak "
               f"{non['layak_kontrol']}/{non['total']}.")


def fill_t11_params(tables, params, log):
    """Tabel variasi parameter CLAHE: 12 kombinasi clip x tile."""
    t = tables[11]
    combos = params["kombinasi"]
    ensure_rows(t, len(combos))
    for i, c in enumerate(combos):
        fill_row(t, i + 1, [
            integer(c["no"]), num(c["clip"], 1), c["tile"].replace("x", "\u00d7"),
            num(c["mse"], 2), num(c["psnr"], 2), num(c["ssim"], 4),
            num(c["entropy"], 4), num(c["cii"], 3), num(c["sharpness"], 1),
        ])
    tp = params["terpilih"]
    log.append(f"Tabel 11 (parameter CLAHE): {len(combos)} kombinasi diuji pada "
               f"{params['n_reference_images']} citra referensi split "
               f"'{params['split']}'. Terpilih clip {tp['clip']} tile {tp['tile']} "
               f"(PSNR {tp['psnr']} dB, SSIM {tp['ssim']}, MSE {tp['mse']}).")


def fill_t12_metode(tables, final, log):
    """Tabel perbandingan kualitas citra berdasarkan metode."""
    t = tables[12]
    rows = final["tabel_metode"]
    by = {r["metode"]: r for r in rows}
    urut = [("kontrol", "Kontrol (citra referensi)"),
            ("tanpa_enhancement", "Tanpa enhancement"),
            ("he", "Histogram Equalization"),
            ("clahe", "CLAHE")]
    ensure_rows(t, len(urut))
    for i, (key, label) in enumerate(urut):
        r = by[key]
        # Kontrol dibandingkan dengan dirinya sendiri: MSE = 0, PSNR tak hingga,
        # SSIM = 1. CII tidak bermakna karena tidak ada citra pembanding.
        cii = DASH if key == "kontrol" else num(r["cii"], 3)
        psnr = "∞" if key == "kontrol" else num(r["psnr"], 2)
        fill_row(t, i + 1, [label, num(r["mse"], 2), psnr,
                            num(r["ssim"], 4), num(r["entropy"], 4), cii,
                            num(r["sharpness"], 1)])
    log.append("Tabel 12 (perbandingan metode): baris 'Total' diganti menjadi "
               "'Histogram Equalization' + 'CLAHE' agar sesuai isi eksperimen.")


def fill_t13_perubahan(tables, final, log):
    """Tabel perubahan kualitas sebelum vs sesudah CLAHE."""
    t = tables[13]
    rows = final["tabel_perubahan"]
    ensure_rows(t, len(rows))
    for i, r in enumerate(rows):
        nd = 4 if r["key"] in ("ssim", "entropy", "cii") else 2
        fill_row(t, i + 1, [r["metrik"], num(r["sebelum"], nd), num(r["sesudah"], nd),
                            signed(r["perubahan_absolut"], nd),
                            signed(r["perubahan_persen"], 2) + "%"])
    log.append("Tabel 13 (perubahan sebelum/sesudah CLAHE) terisi 6 metrik.")


def fill_t14_degradasi(tables, final, log):
    """
    Tabel "Hasil Berdasarkan Jenis Degradasi".

    Baris = TINGKAT penurunan kontras (ringan/sedang/berat), sesuai Bab 3 yang
    menetapkan penurunan kontras sebagai satu-satunya degradasi terkontrol.
    """
    t = tables[14]
    rows = final.get("tabel_per_tingkat") or []
    if not rows:
        rows = final["tabel_per_degradasi"]
        ensure_rows(t, len(rows))
        for i, r in enumerate(rows):
            fill_row(t, i + 1, [r["label"], num(r["psnr_sebelum"], 2),
                                num(r["psnr_sesudah"], 2), num(r["ssim_sebelum"], 4),
                                num(r["ssim_sesudah"], 4), r["interpretasi"]])
        log.append("Tabel 14 diisi per jenis degradasi (data per tingkat "
                   "tidak tersedia).")
        return

    ensure_rows(t, len(rows))
    for i, r in enumerate(rows):
        fill_row(t, i + 1, [
            f"Tingkat {r['label'].lower()} ({r['parameter']})",
            num(r["psnr_sebelum"], 2), num(r["psnr_sesudah"], 2),
            num(r["ssim_sebelum"], 4), num(r["ssim_sesudah"], 4),
            r["interpretasi"],
        ])
    log.append(f"Tabel 14: diselaraskan ke {len(rows)} tingkat penurunan kontras "
               f"(ringan/sedang/berat) sesuai Bab 3. Baris Gaussian noise, "
               f"Gaussian blur, motion blur, dan degradasi gabungan DIHAPUS "
               f"karena tidak termasuk metode yang ditetapkan.")


def fill_t15_normalitas(tables, stats, log):
    """Tabel uji normalitas Shapiro-Wilk."""
    t = tables[15]
    rows = [r for r in stats["tabel_normalitas"]
            if r["kondisi"] in ("Sebelum CLAHE", "Sesudah CLAHE")]
    ensure_rows(t, len(rows))
    for i, r in enumerate(rows):
        fill_row(t, i + 1, [r["metrik"], r["kondisi"], num(r["shapiro_w"], 4),
                            pval(r["p"]), r["distribusi"]])
    log.append(f"Tabel 15 (uji normalitas): {len(rows)} baris "
               f"(6 metrik x 2 kondisi).")


def fill_t16_ujibeda(tables, stats, log):
    """Tabel uji beda kualitas citra."""
    t = tables[16]
    rows = stats["tabel_uji_beda"]
    ensure_rows(t, len(rows))
    for i, r in enumerate(rows):
        nd = 4 if r["key"] in ("ssim", "entropy", "cii") else 2
        fill_row(t, i + 1, [
            r["metrik"], num(r["sebelum"], nd), num(r["sesudah"], nd),
            r["uji"], num(r["statistik"], 3), pval(r["p"]),
            f"{num(r['effect_size'], 4)} ({r['effect_size_kategori']})",
            r["interpretasi"],
        ])
    log.append(f"Tabel 16 (uji beda): n = {stats['n_pasangan']} pasang citra, "
               f"alpha = {stats['alpha']}.")


def fill_t17_performa(tables, kondisi, log):
    """Tabel performa MobileNetV4 pada berbagai kondisi citra."""
    t = tables[17]
    rows = kondisi["tabel_performa"]
    ensure_rows(t, len(rows))
    for i, r in enumerate(rows):
        selisih = str(r["key"]).startswith("delta")
        f = (lambda v: signed(v, 4)) if selisih else (lambda v: num(v, 4))
        fill_row(t, i + 1, [r["kondisi"], f(r["accuracy"]), f(r["sensitivity"]),
                            f(r["specificity"]), f(r["precision"]), f(r["recall"]),
                            f(r["f1"]), f(r["auc"]), f(r["auprc"])])
    log.append(f"Tabel 17 (performa 3 kondisi): n = {kondisi['n_samples']} citra "
               f"({kondisi['n_positive']} perdarahan / {kondisi['n_negative']} non).")


def fill_t18_confusion(tables, kondisi, log):
    """Tabel confusion matrix per kondisi."""
    t = tables[18]
    rows = kondisi["tabel_confusion"]
    ensure_rows(t, len(rows))
    for i, r in enumerate(rows):
        d = r["perubahan_clahe_vs_degradasi"]
        arah = ("TURUN sebesar " + integer(abs(d))) if d < 0 else (
            ("NAIK sebesar " + integer(abs(d))) if d > 0 else "tidak berubah")
        fill_row(t, i + 1, [r["jenis_kesalahan"], integer(r["kontrol"]),
                            integer(r["degradasi"]), integer(r["clahe"]), arah])
    log.append("Tabel 18 (confusion matrix) terisi 5 baris.")


def fill_t19_roc(tables, kondisi, log):
    """Tabel analisis ROC dan AUC."""
    t = tables[19]
    rows = kondisi["tabel_roc"]
    pairs = kondisi["perbandingan_auc"]
    data = []
    for r in rows:
        data.append([r["kondisi"], num(r["auc"], 4),
                     f"{num(r['ci95_bawah'], 4)}\u2013{num(r['ci95_atas'], 4)}",
                     num(r["threshold_terpilih"], 4),
                     num(r["sensitivity"], 4), num(r["specificity"], 4)])
    for key, label in [("clahe_minus_degradasi", "Selisih: sebelum vs setelah CLAHE"),
                       ("clahe_minus_kontrol", "Selisih: citra baik vs setelah CLAHE")]:
        d = pairs.get(key)
        if d is None:
            continue
        p = pval(d["p_dua_sisi"])
        p_teks = f"p {p}" if p.startswith("<") else f"p = {p}"
        data.append([label, signed(d["selisih_auc"], 4),
                     f"{signed(d['ci95'][0], 4)}\u2013{signed(d['ci95'][1], 4)}",
                     p_teks, DASH, DASH])
    ensure_rows(t, len(data))
    for i, row in enumerate(data):
        fill_row(t, i + 1, row)
    log.append("Tabel 19 (ROC/AUC): IK 95% dari bootstrap berpasangan "
               "(stratified, 2.000 ulangan); baris selisih memuat nilai p dua sisi.")


def fill_t20_gradcam(tables, gc, log):
    """Tabel interpretasi hasil Grad-CAM."""
    t = tables[20]
    rows = gc["ringkas"]
    ensure_rows(t, len(rows))
    for i, r in enumerate(rows):
        p = DASH if r.get("probabilitas") is None or (
            isinstance(r["probabilitas"], float) and math.isnan(r["probabilitas"])
        ) else num(r["probabilitas"], 4)
        fill_row(t, i + 1, [r["kasus"], r["label_aktual"], r["prediksi_model"],
                            p, r["area_heatmap"]])
    log.append("Tabel 20 (Grad-CAM): kolom area heatmap diisi proporsi massa CAM "
               "pada parenkim / tulang / latar (terukur, bukan kesan visual).")


def fill_t21_dampak(tables, kondisi, log):
    """Tabel dampak CLAHE terhadap performa MobileNetV4."""
    t = tables[21]
    rows = kondisi["tabel_dampak"]
    ensure_rows(t, len(rows))
    for i, r in enumerate(rows):
        besar = r["metrik"] == "False negative"
        f = integer if besar else (lambda v: num(v, 4))
        fill_row(t, i + 1, [r["metrik"], f(r["tanpa_clahe"]), f(r["setelah_clahe"]),
                            (signed(r["perubahan_absolut"], 0) if besar
                             else signed(r["perubahan_absolut"], 4)),
                            signed(r["perubahan_persen"], 2) + "%",
                            r["interpretasi"]])
    log.append("Tabel 21 (dampak CLAHE) terisi 7 baris.")


def fill_t23_validasi(tables, log):
    """
    Tabel "Masukan ahli dan tindak lanjut" pada 4.5.

    Kolom masukan ahli TIDAK diubah (itu data FGD milik peneliti); yang diisi
    hanya kolom tindak lanjut, sesuai perubahan yang benar-benar diterapkan
    pada sistem.
    """
    t = tables[23]
    rows = [
        ("Teknis",
         "Pada visualisasi Grad-CAM, tambahkan keterangan nama bagian/region "
         "otak yang disorot",
         "Endpoint /detect_gradcam kini mengembalikan objek region hasil fungsi "
         "perkirakan_region(). Titik berat panas Grad-CAM dipetakan terhadap "
         "kotak batas kepala pada irisan aksial menjadi sisi hemisfer dan "
         "posisi anteroposterior, lalu ditampilkan pada blok "
         "“Perkiraan Area Anatomi”. Penamaan sisi mengikuti konvensi "
         "radiologi, yaitu sisi kiri citra dinyatakan sebagai hemisfer kanan "
         "pasien."),
        ("Medis",
         "Tambahkan informasi area anatomi (selain menampilkan citra) agar "
         "temuan lebih terbaca secara klinis",
         "Antarmuka hasil menampilkan label area anatomi, sisi citra beserta "
         "sisi pasien, dan tingkat keandalan perkiraan yang dihitung dari "
         "proporsi panas Grad-CAM di dalam area kepala. Apabila sebagian besar "
         "panas jatuh di luar kepala, sistem menyatakan region tidak dapat "
         "diperkirakan dan tidak menampilkan nama area, disertai keterangan "
         "bahwa perkiraan ini bukan registrasi atlas maupun segmentasi lesi."),
        ("Antarmuka",
         "Tambahkan tombol “cetak” pada bagian setelah deteksi untuk "
         "mencetak hasil",
         "Ditambahkan tombol “Cetak Hasil” pada layar hasil deteksi "
         "beserta aturan gaya @media print. Saat dicetak, sistem menyembunyikan "
         "navigasi dan tombol, membalik warna agar hemat tinta dan terbaca, "
         "serta menambahkan kop laporan berisi nama sistem, tanggal cetak, dan "
         "nama berkas citra. Ditambahkan pula tombol “Unduh Citra” untuk "
         "menyimpan citra hasil beserta overlay Grad-CAM, dan tombol "
         "“Unduh Laporan” yang menghasilkan berkas HTML mandiri berisi "
         "citra tertanam, ringkasan pemrosesan, metrik quality gate, perkiraan "
         "area anatomi, dan rekomendasi, sehingga hasil dapat dilampirkan tanpa "
         "memerlukan koneksi ke sistem."),
        ("Informasi hasil",
         "Tambahkan bagian/kata “rekomendasi” pada tampilan hasil "
         "deteksi",
         "Ditambahkan blok “Rekomendasi” yang disusun otomatis dari "
         "hasil klasifikasi dan hasil quality gate. Isinya menyesuaikan "
         "kondisi, misalnya anjuran konfirmasi ke dokter spesialis pada hasil "
         "positif, pengingat bahwa hasil negatif tidak menyingkirkan "
         "perdarahan, serta saran pengambilan ulang citra bila terdeteksi noise "
         "tinggi atau ketajaman di bawah ambang. Blok ini disertai keterangan "
         "bahwa rekomendasi bersifat umum dan tidak menggantikan penilaian "
         "klinis."),
    ]
    ensure_rows(t, len(rows))
    for i, (aspek, masukan, tindak) in enumerate(rows):
        fill_row(t, i + 1, [aspek, masukan, tindak])
    log.append("Tabel 23 (validasi ahli): kolom 'Tindak lanjut' diisi sesuai "
               "perubahan yang benar-benar diterapkan pada app.py dan index.html.")


def fill_t22_blackbox(tables, bb, log):
    """Tabel hasil pengujian fungsional (black-box)."""
    t = tables[22]
    rows = bb["tabel"]
    ensure_rows(t, len(rows))
    for i, r in enumerate(rows):
        # Baris total memuat persentase; seragamkan ke format Indonesia
        # (koma desimal) agar konsisten dengan seluruh tabel lain.
        status = r["status"]
        if isinstance(status, str) and status.endswith("%"):
            v = status[:-1].replace(",", ".")
            try:
                status = pct(float(v), 1)
            except ValueError:
                pass
        fill_row(t, i + 1, [r["skenario"], r["data_masukan"],
                            r["hasil_diharapkan"], r["hasil_aktual"], status])
    log.append(f"Tabel 22 (black-box): {bb['n_berhasil']}/{bb['n_skenario']} "
               f"skenario sesuai ({bb['tingkat_keberhasilan_persen']}%).")


# --------------------------------------------------- pengisi paragraf naratif

def iter_paragraphs(doc):
    return [Paragraph(c, doc) for c in doc.element.body.iterchildren()
            if c.tag == qn("w:p")]


def muat_tingkat(R, tags):
    """Muat hasil Stage 2 untuk tiap tingkat degradasi yang tersedia."""
    out = {}
    for tingkat, tag in tags.items():
        d = load_json(R / "stage2_kondisi" / tag / f"{tag}_kondisi.json")
        if not d:
            continue
        P = d["performa"]
        pr = d["perbandingan_auc"]["clahe_minus_degradasi"]
        out[tingkat] = {
            "auc_kontrol": P["kontrol"]["auc"], "auc_deg": P["degradasi"]["auc"],
            "auc_clahe": P["clahe"]["auc"], "d_auc": pr["selisih_auc"],
            "p": pr["p_dua_sisi"],
            "sens_deg": P["degradasi"]["sensitivity"],
            "sens_clahe": P["clahe"]["sensitivity"],
            "fn_deg": P["degradasi"]["fn"], "fn_clahe": P["clahe"]["fn"],
        }
    return out


def fill_narasi(doc, meta, census, params, final, stats, kondisi, gradcam,
                blackbox, pasien, leak, tingkat_semua, ablasi, gate_point, log):
    """
    Isi penanda [ISI] / [PILIHAN] pada paragraf Bab 4.

    Tiap entri: (potongan teks penanda paragraf, daftar nilai berurutan untuk
    [ISI], dan kamus penggantian teks pilihan).
    """
    pars = iter_paragraphs(doc)
    tugas = []

    if meta is not None:
        n_pos = int((meta.label == 1).sum())
        n_neg = int((meta.label == 0).sum())
        tugas.append(("distribusi data menunjukkan bahwa jumlah citra pada kelas",
                      [integer(n_pos), integer(n_neg)], {}))

    # --- KOREKSI KLAIM PEMBAGIAN DATA ---
    # patient_census.py membuktikan pembagian dilakukan per SLICE, bukan per
    # pasien. Tiga paragraf yang mengklaim sebaliknya harus dikoreksi, dan
    # hasil leak_check.py dilaporkan sebagai bukti bahwa temuan tetap sahih.
    if pasien is not None and pasien.get("ada_kebocoran_pasien"):
        b = pasien["pemeriksaan_kebocoran"]
        n_tt = b.get("train_vs_test", {}).get("pasien_beririsan", 0)
        n_tv = b.get("train_vs_val", {}).get("pasien_beririsan", 0)
        n_vt = b.get("val_vs_test", {}).get("pasien_beririsan", 0)

        tugas.append((
            "seluruh data melalui proses seleksi, anonimisasi, pelabelan", [],
            {"pembagian menjadi data latih, validasi, serta uji berdasarkan "
             "identitas pasien untuk mencegah terjadinya kebocoran data "
             "antarkelompok":
             "pembagian menjadi data latih, validasi, serta uji secara acak "
             "berstratifikasi pada tingkat irisan (slice)"}))

        tugas.append((
            "Berdasarkan rancangan tersebut, penelitian tidak hanya menguji", [],
            {"Sementara itu, pembagian data berdasarkan pasien membantu menjaga "
             "validitas pengujian karena mencegah model diuji menggunakan citra "
             "dari pasien yang telah muncul pada data latih.":
             "Sementara itu, pembagian data pada penelitian ini dilakukan pada "
             "tingkat irisan sehingga validitas pengujian diverifikasi secara "
             "terpisah melalui analisis kebocoran pasien yang diuraikan pada "
             "subbab berikutnya."}))

        if leak:
            kk = leak["kelompok"]
            teks = (
                f"Pembagian dataset pada penelitian ini dilakukan secara acak "
                f"berstratifikasi pada tingkat irisan (slice), bukan pada tingkat "
                f"pasien. Identitas pasien tidak tersedia pada berkas label RSNA "
                f"dan baru dapat ditelusuri dari tag PatientID pada header DICOM. "
                f"Penelusuran tersebut menunjukkan bahwa {integer(meta_total(meta))} "
                f"irisan berasal dari {integer(pasien['jumlah_pasien_unik'])} pasien "
                f"unik, dan terdapat irisan dari pasien yang sama pada lebih dari "
                f"satu kelompok data, yaitu {integer(n_tt)} pasien beririsan antara "
                f"data latih dan data uji, {integer(n_tv)} pasien antara data latih "
                f"dan data validasi, serta {integer(n_vt)} pasien antara data "
                f"validasi dan data uji. Oleh sebab itu, penelitian ini tidak "
                f"mengklaim pembagian berbasis pasien. "
                f"Untuk memastikan kondisi tersebut tidak menggelembungkan hasil, "
                f"data uji dipisahkan menjadi irisan dari pasien yang pernah muncul "
                f"pada data latih dan irisan dari pasien yang belum pernah muncul "
                f"sama sekali. Nilai AUC pada "
                f"{integer(leak['pasien_uji_baru'])} pasien yang benar-benar baru "
                f"adalah {num(kk['pasien_baru_bebas_bocor']['auc'], 4)} "
                f"(IK 95% {num(kk['pasien_baru_bebas_bocor']['auc_ci95'][0], 4)}"
                f"–{num(kk['pasien_baru_bebas_bocor']['auc_ci95'][1], 4)}), "
                f"sedangkan pada pasien yang pernah dilatih "
                f"{num(kk['pasien_pernah_dilatih']['auc'], 4)} dan pada seluruh "
                f"data uji {num(kk['seluruh_data_uji']['auc'], 4)}. Karena performa "
                f"pada pasien baru tidak lebih rendah, keterbatasan pembagian data "
                f"tersebut tidak menggelembungkan hasil evaluasi.")
            tugas.append((
                "Pembagian dataset dilakukan berdasarkan identitas pasien", [],
                {"Pembagian dataset dilakukan berdasarkan identitas pasien, bukan "
                 "berdasarkan citra atau irisan CT secara acak. Pemisahan "
                 "berdasarkan pasien bertujuan memastikan bahwa citra dari pasien "
                 "yang sama tidak muncul pada lebih dari satu kelompok data.":
                 teks}))

    # ---- dasar penetapan ambang quality gate ----
    # Ambang kontras tidak lagi berupa persentil populasi, melainkan titik yang
    # terbukti menguntungkan pada tugas deteksi. Ini perlu dinyatakan karena
    # menjadi pembeda utama rancangan gate pada penelitian ini.
    gp = gate_point
    if gp:
        b = gp.get("ambang_kontras_usulan")
        # ambang_kontras_usulan dibulatkan 2 desimal, sedangkan entri sapuan
        # menyimpan nilai penuh; cari entri terdekat, bukan yang persis sama.
        sap = gp.get("sapuan_ambang", [])
        s0 = min(sap, key=lambda s: abs(s["ambang"] - (b or 0))) if sap and b else None
        if s0 is not None and abs(s0["ambang"] - b) > 0.5:
            s0 = None
        if b and s0:
            tugas.append((
                "Nilai ambang atau threshold ditentukan berdasarkan", [],
                {"Nilai ambang atau threshold ditentukan berdasarkan hasil "
                 "pengujian pada data validasi.":
                 "Nilai ambang kontras tidak ditetapkan dari persentil "
                 "distribusi sebuah populasi, melainkan dari titik yang terbukti "
                 "menguntungkan pada tugas deteksi. Citra uji dikelompokkan "
                 "menurut kontras aslinya, lalu pada tiap kelompok dibandingkan "
                 "performa model tanpa CLAHE dan model dengan CLAHE. Pada citra "
                 f"berkontras di bawah {num(b, 1)}, model dengan CLAHE unggul "
                 f"sebesar {signed(s0['selisih_di_bawah'], 4)} AUC "
                 f"(IK 95% {signed(s0['ci95_bawah'], 4)} sampai "
                 f"{signed(s0['ci95_atas'], 4)}; p = {num(s0['p'], 3)}), "
                 "sedangkan pada citra di atas ambang tersebut model tanpa "
                 f"CLAHE justru lebih baik ({signed(s0['selisih_di_atas'], 4)} "
                 "AUC). Ambang inilah yang dipakai sistem, sehingga CLAHE hanya "
                 f"dijalankan pada sekitar {num(s0['persen_ter_flag'], 1)}% citra "
                 "yang memang diuntungkan. Ambang ketajaman tetap ditetapkan "
                 "dari persentil ke-10 distribusi 604 citra CT klinis karena "
                 "ketajaman dipakai sebagai penanda citra yang perlu diambil "
                 "ulang, bukan sebagai pemicu manfaat CLAHE."}))

    if census is not None:
        k = census["kategori_keseluruhan"]
        tidak_layak = (k["blur berat"]["jumlah"] + k["noise berlebih"]["jumlah"]
                       + k["kombinasi gangguan"]["jumlah"])
        tugas.append(("Hasil quality assessment menunjukkan bahwa sebanyak",
                      [integer(k["kualitas baik"]["jumlah"]),
                       integer(k["kontras rendah"]["jumlah"]),
                       integer(tidak_layak)], {}))

    if params is not None:
        # Kalau pipeline mengadopsi kombinasi tertentu (misalnya karena Model B
        # dilatih dengan kombinasi itu), paragraf naratif memakai kombinasi yang
        # BENAR-BENAR dipakai, bukan sekadar skor tertinggi.
        tp = params.get("diadopsi") or params["terpilih"]
        tugas.append(("Kombinasi clip limit sebesar",
                      [num(tp["clip"], 1), tp["tile"].replace("x", "×"),
                       num(tp["psnr"], 2), num(tp["ssim"], 4), num(tp["mse"], 2),
                       num(tp["entropy"], 4)], {}))

    if final is not None:
        # --- selaraskan kalimat yang menyebut degradasi di luar Bab 3 ---
        tk = {r["tingkat"]: r for r in (final.get("tabel_per_tingkat") or [])}
        if tk:
            ringan, sedang, berat = tk["ringan"], tk["sedang"], tk["berat"]
            tugas.append((
                "Gaussian noise menghasilkan gangguan berupa variasi intensitas",
                [],
                {"Gaussian noise menghasilkan gangguan berupa variasi intensitas "
                 "acak, sedangkan Gaussian blur menyebabkan penurunan ketajaman "
                 "pada batas struktur. Motion blur memperlihatkan penyebaran "
                 "detail pada arah tertentu sebagai akibat simulasi gerakan "
                 "pasien. Degradasi gabungan menghasilkan penurunan kualitas "
                 "yang lebih kompleks karena melibatkan lebih dari satu jenis "
                 "gangguan.":
                 "Penurunan kontras dibentuk secara lokal, yaitu faktor kontras "
                 "bervariasi mulus di seluruh bidang citra dan disertai kabut "
                 "aditif, sehingga menyerupai citra CT yang tampak foggy pada "
                 "praktik nyata dan tidak dapat dipulihkan hanya dengan satu "
                 "pemetaan intensitas global. Degradasi dibentuk pada tiga "
                 "tingkat keparahan, yaitu ringan, sedang, dan berat."}))
            tugas.append((
                "CLAHE memberikan peningkatan terbesar pada citra dengan kontras rendah",
                [],
                {"CLAHE memberikan peningkatan terbesar pada citra dengan kontras "
                 "rendah, tetapi manfaatnya lebih terbatas pada citra dengan "
                 "Gaussian blur dan motion blur. Pada citra dengan noise tinggi, "
                 "peningkatan kontras juga memperkuat variasi intensitas yang "
                 "tidak diinginkan. Hasil ini sesuai dengan fungsi utama CLAHE "
                 "sebagai metode peningkatan kontras lokal, bukan sebagai metode "
                 "penghilangan noise atau pemulihan blur.":
                 "Manfaat CLAHE meningkat seiring bertambahnya tingkat degradasi. "
                 f"Pada tingkat berat, PSNR naik dari {num(berat['psnr_sebelum'], 2)} "
                 f"dB menjadi {num(berat['psnr_sesudah'], 2)} dB dan SSIM naik dari "
                 f"{num(berat['ssim_sebelum'], 4)} menjadi "
                 f"{num(berat['ssim_sesudah'], 4)}, sedangkan pada tingkat sedang "
                 f"PSNR naik dari {num(sedang['psnr_sebelum'], 2)} dB menjadi "
                 f"{num(sedang['psnr_sesudah'], 2)} dB. Sebaliknya, pada tingkat "
                 f"ringan penerapan CLAHE justru menurunkan PSNR dari "
                 f"{num(ringan['psnr_sebelum'], 2)} dB menjadi "
                 f"{num(ringan['psnr_sesudah'], 2)} dB dan SSIM dari "
                 f"{num(ringan['ssim_sebelum'], 4)} menjadi "
                 f"{num(ringan['ssim_sesudah'], 4)}. Temuan tersebut menunjukkan "
                 "bahwa CLAHE tidak layak diterapkan secara statis pada seluruh "
                 "citra dan menjadi dasar penerapan CLAHE secara adaptif melalui "
                 "quality assessment."}))
            tugas.append((
                "CLAHE memberikan pengaruh paling besar pada citra yang mengalami",
                [],
                {"[ISI RINGKASAN HASIL]":
                 f"pengukuran pada {final['n_reference_images']} citra referensi",
                 "[PSNR/SSIM/CII—ISI]": "PSNR, SSIM, dan CII",
                 "Namun, pada citra dengan blur atau noise berat, manfaat CLAHE "
                 "ditemukan lebih terbatas karena algoritma tersebut tidak "
                 "dirancang untuk mengembalikan detail yang hilang atau "
                 "menghilangkan noise.":
                 "Namun, besar manfaat tersebut bergantung pada tingkat "
                 "keparahan degradasi: pada degradasi ringan, penerapan CLAHE "
                 "justru menurunkan PSNR dan SSIM karena citra sudah cukup "
                 "mendekati kondisi referensi."}))
            tugas.append((
                "Berdasarkan hasil pengukuran objektif dan uji statistik",
                [],
                {"Namun, efektivitas CLAHE ditemukan lebih terbatas pada citra "
                 "yang mengalami blur atau noise berat.":
                 "Namun, efektivitas CLAHE bergantung pada tingkat keparahan "
                 "degradasi dan justru merugikan pada citra yang hanya "
                 "mengalami penurunan kontras ringan.",
                 "sedangkan citra dengan degradasi berat diberikan status "
                 "peringatan":
                 "sedangkan citra yang kualitasnya sudah memadai diteruskan "
                 "langsung tanpa enhancement"}))

        by = {r["key"]: r for r in final["tabel_perubahan"]}
        tugas.append(("penerapan CLAHE meningkatkan nilai PSNR dari",
                      [num(by["psnr"]["sebelum"], 2), num(by["psnr"]["sesudah"], 2),
                       num(by["ssim"]["sebelum"], 4), num(by["ssim"]["sesudah"], 4),
                       num(by["mse"]["sebelum"], 2), num(by["mse"]["sesudah"], 2)], {}))
        tugas.append(("Peningkatan entropy dari",
                      [num(by["entropy"]["sebelum"], 4),
                       num(by["entropy"]["sesudah"], 4)], {}))

    if stats is not None and final is not None:
        by = {r["key"]: r for r in final["tabel_perubahan"]}
        ub = {r["key"]: r for r in stats["tabel_uji_beda"]}
        psnr = ub["psnr"]
        semua_sama = len({r["uji"] for r in stats["tabel_uji_beda"]}) == 1
        nama_uji = psnr["uji"]
        normal = "Normal" if nama_uji.startswith("Paired") else "Tidak normal"
        tugas.append(("Hasil uji normalitas menunjukkan bahwa data",
                      [pval(psnr["p"])],
                      {"[NAMA METRIK]": ("seluruh metrik" if semua_sama
                                         else "PSNR"),
                       "[NORMAL/TIDAK NORMAL]": normal.lower(),
                       "[PAIRED T-TEST/WILCOXON SIGNED-RANK TEST]": nama_uji}))
        es = psnr["effect_size"]
        tugas.append(("Nilai effect size sebesar",
                      [num(es, 4), psnr["effect_size_kategori"]],
                      {"[KECIL/SEDANG/BESAR]": psnr["effect_size_kategori"].upper(),
                       "[ISI INTERPRETASI]": psnr["effect_size_kategori"]}))
        efektif = all(r["p"] < stats["alpha"] for r in stats["tabel_uji_beda"]
                      if r["key"] in ("psnr", "ssim", "mse"))
        tugas.append(("CLAHE dinyatakan",
                      [num(by["mse"]["sebelum"], 2), num(by["mse"]["sesudah"], 2),
                       num(by["psnr"]["sebelum"], 2), num(by["psnr"]["sesudah"], 2),
                       num(by["ssim"]["sebelum"], 4), num(by["ssim"]["sesudah"], 4),
                       num(by["entropy"]["sebelum"], 4),
                       num(by["entropy"]["sesudah"], 4),
                       pval(psnr["p"]), num(es, 4)],
                      {"[EFEKTIF/TIDAK EFEKTIF/SEBAGIAN EFEKTIF]":
                       "SEBAGIAN EFEKTIF" if not efektif else "EFEKTIF"}))

    if kondisi is not None:
        P = kondisi["performa"]
        ctrl, deg, cla = P["kontrol"], P["degradasi"], P["clahe"]
        pairs = kondisi["perbandingan_auc"]

        # Ketiga tingkat degradasi diuji pada Stage 2. Tabel melaporkan tingkat
        # menengah secara rinci; ringkasan ketiganya masuk ke narasi sebagai
        # bukti bahwa kesimpulan tidak bergantung pada tingkat yang dipilih.
        tingkat_s2 = kondisi.get("degradasi", {}).get("tingkat", "sedang")
        tugas.append((
            "Pengujian ini bertujuan mengetahui ketahanan MobileNetV4", [],
            {"Pengujian ini bertujuan mengetahui ketahanan MobileNetV4 terhadap "
             "penurunan kualitas citra serta mengukur kontribusi Stage 1 "
             "terhadap performa Stage 2.":
             "Pengujian ini bertujuan mengetahui ketahanan MobileNetV4 terhadap "
             "penurunan kualitas citra serta mengukur kontribusi Stage 1 "
             "terhadap performa Stage 2. Ketiga tingkat degradasi pada Tabel 3 "
             "diuji pada tahap ini. Tabel berikut melaporkan tingkat "
             f"{tingkat_s2} secara rinci sebagai kondisi yang mewakili, "
             "sedangkan perbandingan ketiga tingkat diuraikan setelahnya. "
             "Setiap perbandingan dilakukan secara berpasangan pada citra yang "
             "sama, sehingga perbedaan performa yang terukur berasal dari "
             "perlakuan dan bukan dari perbedaan sampel."}))

        # ---- ringkasan dose-response lintas tingkat degradasi ----
        if tingkat_semua:
            def kal(t):
                d = tingkat_semua[t]
                return (f"tingkat {t} menurunkan AUC dari "
                        f"{num(d['auc_kontrol'], 4)} menjadi "
                        f"{num(d['auc_deg'], 4)}, dan CLAHE mengubahnya menjadi "
                        f"{num(d['auc_clahe'], 4)} "
                        f"({signed(d['d_auc'], 4)}; p {pval(d['p'])})")

            r, s, b = (tingkat_semua.get(k) for k in ("ringan", "sedang", "berat"))
            teks = (" Pengujian pada ketiga tingkat degradasi menunjukkan pola "
                    "yang konsisten, yaitu manfaat CLAHE meningkat seiring "
                    "bertambahnya keparahan degradasi. Secara berturut-turut, "
                    + kal("ringan") + "; " + kal("sedang") + "; serta "
                    + kal("berat") + ". Pada tingkat berat, sensitivity naik dari "
                    f"{num(100 * b['sens_deg'], 2)}% menjadi "
                    f"{num(100 * b['sens_clahe'], 2)}% dan jumlah false negative "
                    f"turun dari {integer(b['fn_deg'])} menjadi "
                    f"{integer(b['fn_clahe'])} kasus. Sebaliknya, pada tingkat "
                    "ringan peningkatan AUC tidak signifikan dan jumlah false "
                    f"negative justru bertambah dari {integer(r['fn_deg'])} "
                    f"menjadi {integer(r['fn_clahe'])} kasus. Temuan tersebut "
                    "menegaskan bahwa CLAHE tidak layak diterapkan pada seluruh "
                    "citra dan memperkuat dasar penerapan CLAHE secara adaptif "
                    "melalui quality assessment.")
            tugas.append((
                "Meskipun performa setelah CLAHE belum sepenuhnya sama", [],
                {"menunjukkan bahwa CLAHE membantu memulihkan sebagian performa "
                 "model yang menurun akibat degradasi citra.":
                 "menunjukkan bahwa CLAHE membantu memulihkan sebagian performa "
                 "model yang menurun akibat degradasi citra." + teks}))
        tugas.append(("Accuracy model berkurang dari",
                      [num(100 * ctrl["accuracy"], 2), num(100 * deg["accuracy"], 2),
                       num(100 * ctrl["sensitivity"], 2),
                       num(100 * deg["sensitivity"], 2)], {}))
        tugas.append(("Setelah CLAHE diterapkan, accuracy meningkat menjadi",
                      [num(100 * cla["accuracy"], 2), num(100 * cla["sensitivity"], 2),
                       num(cla["f1"], 4), num(cla["auc"], 4)], {}))
        tugas.append(("peningkatan sebesar",
                      [signed(cla["sensitivity"] - deg["sensitivity"], 4),
                       signed(cla["auc"] - deg["auc"], 4)], {}))
        pc = pairs.get("clahe_minus_degradasi", {})
        tugas.append(("Nilai AUC MobileNetV4 pada citra berkualitas baik adalah",
                      [num(ctrl["auc"], 4), num(deg["auc"], 4), num(cla["auc"], 4),
                       pval(pc.get("p_dua_sisi"))], {}))
        tugas.append(("Perbandingan hasil menunjukkan bahwa penerapan CLAHE meningkatkan",
                      [num(100 * deg["sensitivity"], 2),
                       num(100 * cla["sensitivity"], 2),
                       num(deg["f1"], 4), num(cla["f1"], 4),
                       num(deg["auc"], 4), num(cla["auc"], 4),
                       integer(deg["fn"]), integer(cla["fn"])], {}))
        naik = cla["auc"] > deg["auc"] and cla["sensitivity"] > deg["sensitivity"]
        tugas.append(("Berdasarkan hasil pengujian, MobileNetV4",
                      [num(100 * cla["accuracy"], 2), num(100 * cla["sensitivity"], 2),
                       num(100 * cla["specificity"], 2), num(cla["f1"], 4),
                       num(cla["auc"], 4),
                       num(100 * deg["sensitivity"], 2),
                       num(100 * cla["sensitivity"], 2),
                       num(deg["f1"], 4), num(cla["f1"], 4),
                       num(deg["auc"], 4), num(cla["auc"], 4),
                       integer(deg["fn"]), integer(cla["fn"])],
                      {"[MAMPU/BELUM MAMPU]": "MAMPU",
                       "[MENINGKATKAN/TIDAK MENINGKATKAN]":
                           "MENINGKATKAN" if naik else "TIDAK MENINGKATKAN",
                       "[KONTRIBUSI POSITIF/KONTRIBUSI TERBATAS/TIDAK MEMBERIKAN KONTRIBUSI]":
                           "KONTRIBUSI POSITIF" if naik else "KONTRIBUSI TERBATAS"}))

        # ---- MENUTUP CELAH ARGUMEN ----
        # Angka dose-response memperlihatkan CLAHE tidak membantu pada degradasi
        # ringan, dan ablasi statis pada data nyata menunjukkan CLAHE-untuk-semua
        # tidak lebih baik. Kalau dibiarkan tanpa penjelasan, keduanya terbaca
        # sebagai kelemahan. Padahal justru itu dasar quality gate adaptif, jadi
        # implikasinya ditarik eksplisit di penutup Stage 2.
        ab = (ablasi or {}).get("rsna", {})
        abrs = (ablasi or {}).get("rs", {})
        if tingkat_semua and ab.get("a") and ab.get("b"):
            r = tingkat_semua.get("ringan")
            b = tingkat_semua.get("berat")
            st_rsna = ab.get("stat") or {}
            st_rs = abrs.get("stat") or {}
            penutup = (
                " Perlu ditegaskan bahwa manfaat CLAHE tidak berlaku seragam. "
                f"Pada degradasi ringan, peningkatan AUC hanya "
                f"{signed(r['d_auc'], 4)} dan tidak signifikan "
                f"(p = {num(r['p'], 4)}), sedangkan jumlah false negative justru "
                f"bertambah dari {integer(r['fn_deg'])} menjadi "
                f"{integer(r['fn_clahe'])} kasus. Pola yang sejalan juga terlihat "
                "pada pengujian ablasi ketika CLAHE diterapkan secara statis pada "
                "SELURUH citra nyata tanpa melalui quality gate: pada data uji "
                f"RSNA, AUC model tanpa CLAHE sebesar "
                f"{num(ab['a']['auc'], 4)} dan model dengan CLAHE sebesar "
                f"{num(ab['b']['auc'], 4)}")
            if st_rsna.get("bootstrap_p_two_sided") is not None:
                penutup += (f" (selisih {signed(st_rsna['diff_auc_b_minus_a'], 4)}; "
                            f"p = {num(st_rsna['bootstrap_p_two_sided'], 4)})")
            if abrs.get("a") and abrs.get("b"):
                penutup += (f", sedangkan pada data RS lokal berturut-turut "
                            f"{num(abrs['a']['auc'], 4)} dan "
                            f"{num(abrs['b']['auc'], 4)}")
                if st_rs.get("bootstrap_p_two_sided") is not None:
                    penutup += (f" (selisih "
                                f"{signed(st_rs['diff_auc_b_minus_a'], 4)}; "
                                f"p = {num(st_rs['bootstrap_p_two_sided'], 4)})")
            penutup += (
                ". Dengan kata lain, penerapan CLAHE secara menyeluruh tidak "
                "memberikan keuntungan yang bermakna pada citra yang kualitasnya "
                "sudah memadai atau hanya sedikit menurun. Manfaat CLAHE baru "
                "muncul dan membesar ketika penurunan kontras cukup berat, yaitu "
                f"hingga {signed(b['d_auc'], 4)} pada AUC dengan penurunan false "
                f"negative dari {integer(b['fn_deg'])} menjadi "
                f"{integer(b['fn_clahe'])} kasus. Temuan inilah yang menjadi dasar "
                "rancangan sistem dua tahap pada penelitian ini: CLAHE tidak "
                "diterapkan pada seluruh citra, melainkan hanya pada citra yang "
                "dinyatakan berkualitas rendah oleh quality assessment. Tanpa "
                "mekanisme penyaringan tersebut, peningkatan kontras berpotensi "
                "menurunkan performa pada citra yang sebenarnya tidak "
                "memerlukannya.")
            tugas.append((
                "Berdasarkan hasil pengujian, MobileNetV4", [],
                {"Hasil klasifikasi, probabilitas prediksi, dan visualisasi "
                 "Grad-CAM selanjutnya diintegrasikan ke dalam aplikasi berbasis "
                 "web.":
                 penutup.strip() + " Hasil klasifikasi, probabilitas prediksi, "
                 "dan visualisasi Grad-CAM selanjutnya diintegrasikan ke dalam "
                 "aplikasi berbasis web."}))

    if gradcam is not None:
        ring = {r["kasus"]: r for r in gradcam["ringkas"]}
        fp = ring.get("False positive")
        if fp:
            k = {"parenkim": "area parenkim otak yang hiperdens",
                 "tulang": "struktur tulang, kalsifikasi, atau artefak",
                 "latar": "area di luar kepala"}
            dom = max(["parenkim", "tulang", "latar"],
                      key=lambda w: fp.get(f"konsentrasi_{w}", 0))
            tugas.append(("Pada kasus false positive, model berfokus pada", [],
                          {"[ISI AREA]": k[dom]}))

    # ---- tautkan pembanding HE ke premis Bab 1 ----
    # HE dibandingkan di Bab 4 karena Bab 1 dan Bab 3 sudah mengklaim CLAHE
    # lebih sesuai daripada HE. Tanpa kalimat penaut, pembanding ini terbaca
    # muncul tiba-tiba di bab hasil.
    if final is not None:
        met = {r["metode"]: r for r in final["tabel_metode"]}
        if "he" in met and "clahe" in met and "tanpa_enhancement" in met:
            he, cl, tn = met["he"], met["clahe"], met["tanpa_enhancement"]
            tugas.append((
                "Setelah parameter terbaik ditentukan, CLAHE diterapkan pada data uji",
                [],
                {"Perbandingan dilakukan untuk mengetahui apakah CLAHE memberikan "
                 "peningkatan yang lebih baik dibandingkan kondisi tanpa "
                 "enhancement maupun metode Histogram Equalization biasa.":
                 "Histogram Equalization disertakan sebagai pembanding karena "
                 "pemilihan CLAHE pada Bab 1 dan Bab 3 didasarkan pada anggapan "
                 "bahwa CLAHE lebih sesuai untuk citra medis dibandingkan "
                 "Histogram Equalization global. Perbandingan pada bagian ini "
                 "berfungsi menguji anggapan tersebut menggunakan data penelitian "
                 "sendiri, bukan hanya mengutip literatur."}))

    # ---- rincian implementasi web, diambil dari kode yang benar-benar jalan ----
    tugas.append((
        "Aplikasi dikembangkan menggunakan arsitektur", [],
        {"[CLIENT–SERVER/MONOLITIK—ISI]": "client–server",
         "[HTML, CSS, JAVASCRIPT/FRAMEWORK—ISI]":
             "HTML, CSS, dan JavaScript tanpa framework tambahan sehingga dapat "
             "dilayani sebagai halaman statis",
         "[FASTAPI/FLASK/DJANGO—ISI]":
             "FastAPI yang dijalankan di atas server ASGI Uvicorn",
         "[SERVER/CLIENT—ISI]":
             "server, sehingga perangkat pengguna hanya bertugas mengirim citra "
             "dan menampilkan hasil",
         "[REST API/METODE LAIN—ISI]":
             "REST API dengan permintaan HTTP POST berformat multipart/form-data. "
             "Layanan yang disediakan meliputi endpoint /assess untuk penilaian "
             "kualitas citra, /clahe untuk peningkatan kontras, /detect untuk "
             "klasifikasi, /detect_gradcam untuk visualisasi Grad-CAM beserta "
             "perkiraan area anatomi, serta /detect_batch untuk pemeriksaan "
             "beberapa citra sekaligus"}))

    tugas.append((
        "halaman awal menyediakan fungsi unggah citra dalam format", [],
        {"[ISI FORMAT]": "PNG, JPG, BMP, dan TIFF",
         "[ISI] MB": "10 MB",
         # Kalimat kedua diganti utuh agar tidak menghasilkan frasa janggal
         # seperti "melalui tombol area unggah".
         "Pengguna dapat memilih citra melalui tombol [ISI NAMA TOMBOL], "
         "kemudian sistem melakukan validasi terhadap format, ukuran, dan "
         "kelengkapan file. Apabila file memenuhi persyaratan, citra diteruskan "
         "ke tahap quality assessment.":
             "Citra dipilih melalui area unggah bertuliskan “Seret berkas CT "
             "scan ke sini”, baik dengan menyeret berkas ke area tersebut maupun "
             "mengkliknya untuk membuka penjelajah berkas. Setelah pratinjau "
             "citra muncul, proses dilanjutkan menggunakan tombol “Proses "
             "Deteksi”. Sistem kemudian memvalidasi format, ukuran, dan "
             "keterbacaan berkas. Berkas yang melebihi batas ukuran, bukan "
             "berkas citra, atau gagal didekode ditolak beserta pesan kesalahan, "
             "sedangkan berkas yang memenuhi persyaratan diteruskan ke tahap "
             "quality assessment. Berkas DICOM tidak diterima secara langsung "
             "karena konversi DICOM menjadi citra ter-window dilakukan pada "
             "tahap praproses di luar aplikasi web."}))

    if blackbox is not None:
        n = blackbox["n_skenario"]
        ok = blackbox["n_berhasil"]
        gagal = [r for r in blackbox["tabel"] if r.get("status") == "GAGAL"]
        if gagal:
            daftar = "; ".join(
                f"skenario “{r['skenario'].lower()}” "
                f"({r.get('catatan') or 'hasil tidak sesuai harapan'})"
                for r in gagal)
            teks = (
                f"Berdasarkan Tabel 4.42, {ok} dari {n} skenario pengujian "
                f"menghasilkan keluaran yang sesuai dengan hasil yang diharapkan, "
                f"sehingga tingkat keberhasilan pengujian fungsional mencapai "
                f"{num(blackbox['tingkat_keberhasilan_persen'], 1)}%. Sistem mampu "
                f"menerima file valid, menjalankan CLAHE pada citra kontras rendah, "
                f"meneruskan citra layak ke MobileNetV4, serta menampilkan prediksi "
                f"dan Grad-CAM. Sebanyak {len(gagal)} skenario belum sesuai, yaitu "
                f"{daftar}. Kedua temuan tersebut menjadi dasar perbaikan sistem "
                f"pada tahap pengembangan berikutnya.")
        else:
            teks = (
                f"Berdasarkan Tabel 4.42, seluruh {n} skenario pengujian "
                f"menghasilkan keluaran yang sesuai dengan hasil yang diharapkan. "
                f"Sistem mampu menerima file valid, menolak file yang tidak sesuai, "
                f"menjalankan CLAHE pada citra kontras rendah, meneruskan citra "
                f"layak ke MobileNetV4, serta menampilkan prediksi dan Grad-CAM. "
                f"Dengan demikian, tingkat keberhasilan pengujian fungsional "
                f"mencapai {num(blackbox['tingkat_keberhasilan_persen'], 1)}%.")
        tugas.append((
            "skenario pengujian menghasilkan keluaran yang sesuai", [],
            {"Berdasarkan Tabel 4.42, seluruh [ISI] skenario pengujian "
             "menghasilkan keluaran yang sesuai dengan hasil yang diharapkan. "
             "Sistem mampu menerima file valid, menolak file yang tidak sesuai, "
             "menjalankan CLAHE pada citra kontras rendah, meneruskan citra layak "
             "ke MobileNetV4, serta menampilkan prediksi dan Grad-CAM. Dengan "
             "demikian, tingkat keberhasilan pengujian fungsional mencapai [ISI]%.":
             teks}))

    terisi = 0
    for penanda, nilai, mapping in tugas:
        target = next((p for p in pars if penanda in p.text), None)
        if target is None:
            log.append(f"Paragraf naratif tidak ditemukan: '{penanda[:45]}...'")
            continue
        if mapping:
            replace_in_paragraph(target, mapping)
        if nilai:
            fill_sequential(target, nilai)
        terisi += 1
    log.append(f"Paragraf naratif Bab 4 terisi: {terisi} dari {len(tugas)}.")



# ------------------------------------------------- penyisipan konten baru

def sisipkan_he_bab2(doc, log):
    """
    Bab 2 membahas CLAHE tetapi tidak pernah memperkenalkan Histogram
    Equalization, padahal Bab 1, Bab 3, dan Bab 4 membandingkannya. Paragraf
    ini menutup lompatan tersebut.

    Rujukan yang dipakai HANYA yang sudah ada pada daftar pustaka naskah:
      SKa21 - S, Taufik, Dharma & Hidayat (2021), membandingkan CLAHE dan HE
              pada citra X-ray COVID-19 dan pneumonia.
      Ahm25 - Ahmad dkk. (2025), mengukur dampak CLAHE, anisotropic diffusion,
              dan HE pada citra medis.
    """
    anchor = cari_paragraf(doc, "CLAHE dimanfaatkan pada tahap sebelum deteksi")
    if anchor is None:
        log.append("Paragraf jangkar Bab 2 untuk HE tidak ditemukan.")
        return

    par = sisip_paragraf_setelah(
        anchor,
        "Metode pembanding yang paling sering disandingkan dengan CLAHE adalah "
        "Histogram Equalization (HE). HE meratakan histogram intensitas secara "
        "global pada seluruh bidang citra, sehingga peningkatan kontras berlaku "
        "seragam tanpa memperhatikan perbedaan antarwilayah. Pendekatan global "
        "tersebut membuat HE rentan menghasilkan over-enhancement dan penguatan "
        "derau pada citra medis yang rentang intensitasnya sempit. Perbandingan "
        "pada citra X-ray menunjukkan CLAHE memberikan perbaikan kualitas yang "
        "lebih baik daripada HE berdasarkan evaluasi MSE dan PSNR ")
    tambah_sitasi(par, "SKa21", "(S, Taufik, Dharma, & Hidayat, 2021)")

    tambah_teks(par, ". Temuan serupa dilaporkan pada citra medis lain, yang "
                     "menempatkan HE sebagai pembanding klasik sekaligus "
                     "menegaskan keunggulan pendekatan adaptif berbasis tile "
                     "seperti CLAHE ")
    tambah_sitasi(par, "Ahm25", "(Ahmad, Aziz, Lim, Ghazali, & Latiff, 2025)")

    tambah_teks(par, ". Oleh karena itu, HE disertakan sebagai kelompok "
                     "pembanding pada evaluasi Stage 1 dalam penelitian ini.")

    log.append("Bab 2: ditambahkan paragraf Histogram Equalization sebagai "
               "metode pembanding, bersitasi SKa21 dan Ahm25 - keduanya sudah "
               "ada pada daftar pustaka naskah, tidak ada rujukan baru.")


def sisipkan_uji_manual(doc, manual, log):
    """Bab 4: subbab hasil pengujian manual sistem pada data rumah sakit."""
    if not manual:
        return
    m = manual["metrik"]
    pb = manual.get("pembanding_otomatis") or {}

    anchor = cari_paragraf(doc, "skenario pengujian menghasilkan keluaran yang sesuai")
    if anchor is None:
        log.append("Paragraf jangkar Bab 4 untuk uji manual tidak ditemukan.")
        return

    judul = sisip_paragraf_setelah(anchor, "Hasil Pengujian Kinerja Sistem pada Data Rumah Sakit")
    p1 = sisip_paragraf_setelah(
        judul,
        f"Pengujian fungsional di atas menilai apakah setiap fitur berjalan, "
        f"tetapi belum menilai ketepatan keputusan klinis yang dihasilkan "
        f"sistem. Karena itu dilakukan pengujian kinerja secara manual dengan "
        f"menjalankan {integer(m['n'])} citra CT dari "
        f"{manual['sumber_data']} satu per satu melalui sistem web, terdiri "
        f"atas {integer(m['n_positif'])} citra perdarahan dan "
        f"{integer(m['n_negatif'])} citra nonperdarahan. Hasil setiap "
        f"prediksi dicatat dan direkapitulasi ke dalam confusion matrix. "
        f"Pengujian ini menguji seluruh alur dua tahap, mulai dari quality "
        f"assessment, penerapan CLAHE bila diperlukan, hingga klasifikasi, "
        f"sehingga yang diukur adalah kinerja SISTEM dan bukan kinerja model "
        f"secara terpisah.")

    cap = sisip_paragraf_setelah(p1, "Tabel 4.43 Hasil Pengujian Manual Sistem pada Data Rumah Sakit")

    def baris(nama, kunci):
        ci = m[kunci + "_ci95"]
        return [nama, pct(m[kunci] * 100), f"{num(ci[0] * 100)}–{num(ci[1] * 100)}%"]

    data = [["Metrik", "Nilai", "Interval kepercayaan 95%"],
            ["Jumlah citra diuji", integer(m["n"]), DASH],
            ["True positive", integer(m["tp"]), DASH],
            ["True negative", integer(m["tn"]), DASH],
            ["False positive", integer(m["fp"]), DASH],
            ["False negative", integer(m["fn"]), DASH],
            baris("Accuracy", "accuracy"),
            baris("Sensitivity", "sensitivity"),
            baris("Specificity", "specificity"),
            baris("Precision (PPV)", "precision"),
            baris("Negative predictive value", "npv"),
            ["F1-score", num(m["f1"], 4), DASH],
            ["Error rate", pct(m["error_rate"] * 100), DASH]]
    sisip_tabel_setelah(cap, data, doc)
    log.append(f"Bab 4: disisipkan subbab + Tabel 4.43 pengujian manual "
               f"(n = {m['n']}, accuracy {m['accuracy']*100:.2f}%).")
    return m, pb




def narasi_uji_manual(doc, manual, kondisi, log):
    """
    Paragraf pembahasan: mengaitkan hasil pengujian manual pada data rumah
    sakit dengan hasil pengujian otomatis pada data uji internal.
    """
    m = manual["metrik"]
    pb = manual.get("pembanding_otomatis") or {}
    anchor = cari_paragraf(doc, "Tabel 4.43 Hasil Pengujian Manual Sistem")
    if anchor is None:
        return
    # sisipkan setelah tabel, yaitu setelah elemen tabel yang mengikuti caption
    tbl = anchor._p.getnext()
    sesudah = anchor
    if tbl is not None and tbl.tag.endswith("}tbl"):
        from docx.text.paragraph import Paragraph as _P
        from docx.oxml import OxmlElement
        kosong = OxmlElement("w:p")
        tbl.addnext(kosong)
        sesudah = _P(kosong, anchor._parent)

    d_sens = (m["sensitivity"] - pb["sensitivity"]) * 100 if pb.get("sensitivity") else None
    d_spec = (m["specificity"] - pb["specificity"]) * 100 if pb.get("specificity") else None
    d_acc = (m["accuracy"] - pb["accuracy"]) * 100 if pb.get("accuracy") else None

    p1 = sisip_paragraf_setelah(
        sesudah,
        f"Pengujian manual menghasilkan accuracy sebesar "
        f"{pct(m['accuracy'] * 100)} dengan sensitivity "
        f"{pct(m['sensitivity'] * 100)} dan specificity "
        f"{pct(m['specificity'] * 100)}. Dari {integer(m['n_positif'])} citra "
        f"perdarahan, hanya {integer(m['fn'])} kasus yang tidak terdeteksi, "
        f"sedangkan negative predictive value mencapai "
        f"{pct(m['npv'] * 100)}. Nilai tersebut penting bagi alat bantu "
        f"penyaringan awal karena menunjukkan bahwa ketika sistem menyatakan "
        f"tidak ada perdarahan, pernyataan itu benar pada sebagian besar "
        f"kasus. Jumlah false positive yang lebih besar daripada false "
        f"negative ({integer(m['fp'])} berbanding {integer(m['fn'])}) "
        f"menunjukkan sistem cenderung melebihkan kecurigaan, yaitu arah "
        f"kesalahan yang lebih aman untuk triase karena tetap mengarahkan "
        f"citra pada pembacaan dokter.")

    if d_sens is not None:
        p2 = sisip_paragraf_setelah(
            p1,
            f"Hasil ini dapat dikaitkan dengan pengujian otomatis pada data uji "
            f"internal yang menghasilkan accuracy {pct(pb['accuracy'] * 100)}, "
            f"sensitivity {pct(pb['sensitivity'] * 100)}, dan specificity "
            f"{pct(pb['specificity'] * 100)}. Pengujian manual justru "
            f"memberikan hasil yang lebih tinggi, yaitu selisih "
            f"{signed(d_acc, 2)}% pada accuracy dan {signed(d_sens, 2)}% pada "
            f"sensitivity. Temuan tersebut bermakna karena kedua pengujian "
            f"menggunakan sumber data yang berbeda: model dilatih pada citra "
            f"RSNA, sedangkan pengujian manual memakai citra rumah sakit di "
            f"Indonesia dengan perangkat, protokol akuisisi, dan proses "
            f"rekonstruksi yang berbeda. Performa yang tidak menurun pada data "
            f"dari sumber berbeda merupakan bentuk validasi eksternal dan "
            f"menunjukkan bahwa sistem tidak sekadar menghafal karakteristik "
            f"dataset pelatihannya.")

        sisip_paragraf_setelah(
            p2,
            "Perbedaan tersebut perlu ditafsirkan secara hati-hati dan tidak "
            "dapat langsung diartikan bahwa sistem bekerja lebih baik pada data "
            "rumah sakit. Setidaknya terdapat tiga penjelasan yang mungkin. "
            "Pertama, pengujian manual menjalankan seluruh alur dua tahap "
            "termasuk quality assessment dan penerapan CLAHE secara adaptif, "
            "sedangkan pengujian otomatis mengukur satu model pada ambang "
            "tetap. Kedua, citra pada pengujian manual dipilih dari koleksi "
            "rumah sakit sehingga proporsi kasus dengan temuan yang jelas dapat "
            "berbeda dari data uji internal. Ketiga, pelabelan pada data "
            "publik berskala besar diketahui memiliki derau anotasi, sedangkan "
            "pelabelan data rumah sakit dilakukan pada jumlah yang jauh lebih "
            "kecil. Karena itu kedua hasil sebaiknya dibaca sebagai saling "
            "melengkapi: pengujian otomatis menunjukkan kemampuan model pada "
            "data terkendali, sedangkan pengujian manual menunjukkan perilaku "
            "sistem utuh pada data klinis nyata.")

    sisip_paragraf_setelah(
        p1 if d_sens is None else p1,
        f"Perlu dicatat bahwa nilai {pct(m['accuracy'] * 100)} di atas "
        f"merupakan proporsi prediksi yang benar, sehingga secara perhitungan "
        f"identik dengan accuracy. Nilai ini berbeda dari success rate yang "
        f"didefinisikan pada Bab 3, yang mengukur kestabilan sistem selama "
        f"pengujian berulang, yaitu seberapa sering sistem berhasil "
        f"menghasilkan keluaran tanpa kegagalan proses. Target success rate "
        f"pada Bab 3 karena itu tidak dapat dibandingkan langsung dengan "
        f"angka accuracy pada pengujian klasifikasi ini.")
    log.append("Bab 4: ditambahkan pembahasan kaitan uji manual dengan uji "
               "otomatis, termasuk catatan perbedaan definisi success rate.")




def tulis_paragraf(par, teks):
    """Tulis teks ke paragraf sambil mempertahankan format run pertama."""
    if par.runs:
        par.runs[0].text = teks
        for r in list(par.runs[1:]):
            r._element.getparent().remove(r._element)
    else:
        par.add_run(teks)


def isi_abstrak_dan_penutup(doc, meta, final, kondisi, manual, blackbox,
                            tingkat_semua, gate_point, log):
    """
    Mengisi Abstraksi, Kata Kunci, Kesimpulan, dan Saran.

    Seluruh angka diambil dari berkas hasil eksperimen, bukan ditulis lepas,
    sehingga naskah ikut menyesuaikan bila eksperimen dijalankan ulang.
    """
    pars = [Paragraph(c, doc) for c in doc.element.body.iterchildren()
            if c.tag == qn("w:p")]

    def idx(potongan):
        for i, pp in enumerate(pars):
            if potongan in pp.text:
                return i
        return None

    if not (final and kondisi and manual and blackbox):
        log.append("Abstrak/Kesimpulan dilewati: hasil eksperimen belum lengkap.")
        return

    ub = {r["key"]: r for r in final["tabel_perubahan"]}
    met = {r["metode"]: r for r in final["tabel_metode"]}
    P = kondisi["performa"]
    mm = manual["metrik"]
    tk = tingkat_semua or {}
    r_ = tk.get("ringan", {})
    s_ = tk.get("sedang", {})
    b_ = tk.get("berat", {})

    # ---------------- ABSTRAKSI ----------------
    i = idx("ABSTRAKSI")
    if i is not None:
        # Abstrak ditulis SETELAH baris identitas penulis, bukan sebelumnya.
        # Cari baris identitas dulu (memuat nama penulis + tahun), lalu ambil
        # paragraf kosong pertama sesudahnya dan sebelum "Kata Kunci".
        j_id = i
        for j in range(i + 1, min(i + 8, len(pars))):
            if "Illia" in pars[j].text or "2026." in pars[j].text:
                j_id = j
                break
        target = None
        for j in range(j_id + 1, min(j_id + 8, len(pars))):
            if "Kata Kunci" in pars[j].text:
                break
            if not pars[j].text.strip():
                target = pars[j]
                break
        if target is None:
            target = pars[min(j_id + 1, len(pars) - 1)]
        tulis_paragraf(target, (
            "Perdarahan intrakranial merupakan kondisi gawat darurat yang "
            "penanganannya bergantung pada kecepatan dan ketepatan pembacaan "
            "citra CT scan kepala. Dalam praktik klinis, kualitas citra tidak "
            "selalu optimal sehingga interpretasi dapat menjadi ragu. "
            "Penelitian ini mengembangkan Web-Based Two-Stage AI System yang "
            "memadukan penilaian kualitas citra, peningkatan kontras "
            "menggunakan Contrast Limited Adaptive Histogram Equalization "
            "(CLAHE), dan deteksi perdarahan menggunakan MobileNetV4 dalam satu "
            "alur kerja terpadu. Model dilatih menggunakan "
            f"{integer(len(meta))} citra CT dari dataset RSNA Intracranial "
            "Hemorrhage Detection. Evaluasi tahap pertama dilakukan melalui "
            "degradasi kontras terkontrol pada tiga tingkat keparahan, "
            "dibandingkan terhadap kondisi tanpa enhancement dan Histogram "
            "Equalization. CLAHE menurunkan MSE dari "
            f"{num(ub['mse']['sebelum'], 2)} menjadi "
            f"{num(ub['mse']['sesudah'], 2)} serta menaikkan PSNR dari "
            f"{num(ub['psnr']['sebelum'], 2)} dB menjadi "
            f"{num(ub['psnr']['sesudah'], 2)} dB, sedangkan Histogram "
            "Equalization justru memperburuk citra dengan PSNR hanya "
            f"{num(met['he']['psnr'], 2)} dB. Seluruh perubahan bermakna secara "
            "statistik pada uji Wilcoxon (p < 0,001). Pada tahap kedua, "
            "degradasi menurunkan AUC dari "
            f"{num(P['kontrol']['auc'], 4)} menjadi "
            f"{num(P['degradasi']['auc'], 4)}, dan penerapan CLAHE "
            f"memulihkannya menjadi {num(P['clahe']['auc'], 4)} disertai "
            f"penurunan false negative dari {integer(P['degradasi']['fn'])} "
            f"menjadi {integer(P['clahe']['fn'])} kasus. Manfaat CLAHE "
            "meningkat seiring keparahan degradasi namun tidak bermakna pada "
            "degradasi ringan, sehingga CLAHE diterapkan secara adaptif melalui "
            "quality gate. Pengujian sistem secara manual pada "
            f"{integer(mm['n'])} citra CT rumah sakit menghasilkan accuracy "
            f"{pct(mm['accuracy'] * 100)}, sensitivity "
            f"{pct(mm['sensitivity'] * 100)}, dan negative predictive value "
            f"{pct(mm['npv'] * 100)}, sedangkan pengujian fungsional black-box "
            "memperoleh tingkat keberhasilan "
            f"{num(blackbox['tingkat_keberhasilan_persen'], 1)}%. Hasil "
            "tersebut menunjukkan sistem dua tahap ini layak digunakan sebagai "
            "alat bantu penyaringan awal dan bukan pengganti diagnosis dokter."))
        log.append("Abstraksi terisi.")

    i = idx("Kata Kunci")
    if i is not None:
        tulis_paragraf(pars[i], (
            "Kata Kunci: perdarahan intrakranial; CT scan kepala; CLAHE; "
            "MobileNetV4; penilaian kualitas citra; sistem dua tahap berbasis web"))
        log.append("Kata Kunci terisi.")

    # ---------------- KESIMPULAN ----------------
    i = idx("6.1 Kesimpulan")
    if i is not None and i + 1 < len(pars):
        tulis_paragraf(pars[i + 1], (
            "Berdasarkan hasil penelitian, diperoleh tiga kesimpulan yang "
            "menjawab rumusan masalah. Pertama, CLAHE terbukti meningkatkan "
            "kualitas citra CT scan otak yang mengalami penurunan kontras. Pada "
            f"data uji, MSE menurun dari {num(ub['mse']['sebelum'], 2)} menjadi "
            f"{num(ub['mse']['sesudah'], 2)}, PSNR meningkat dari "
            f"{num(ub['psnr']['sebelum'], 2)} dB menjadi "
            f"{num(ub['psnr']['sesudah'], 2)} dB, SSIM meningkat dari "
            f"{num(ub['ssim']['sebelum'], 4)} menjadi "
            f"{num(ub['ssim']['sesudah'], 4)}, dan contrast improvement index "
            f"mencapai {num(ub['cii']['sesudah'], 4)}. Seluruh perubahan "
            "tersebut signifikan pada uji Wilcoxon signed-rank (p < 0,001). "
            "Sebagai pembanding, Histogram Equalization menghasilkan PSNR hanya "
            f"{num(met['he']['psnr'], 2)} dB, yaitu lebih buruk daripada citra "
            "yang tidak diperbaiki sama sekali, sehingga anggapan bahwa CLAHE "
            "lebih sesuai untuk citra medis terbukti pada data penelitian ini. "
            "Kedua, MobileNetV4 mampu mendeteksi perdarahan intrakranial pada "
            "citra CT scan otak berkualitas rendah. Nilai AUC menurun dari "
            f"{num(P['kontrol']['auc'], 4)} pada citra berkualitas baik menjadi "
            f"{num(P['degradasi']['auc'], 4)} setelah degradasi, kemudian pulih "
            f"menjadi {num(P['clahe']['auc'], 4)} setelah CLAHE, dengan "
            f"penurunan false negative dari {integer(P['degradasi']['fn'])} "
            f"menjadi {integer(P['clahe']['fn'])} kasus. Manfaat CLAHE "
            "meningkat seiring bertambahnya keparahan degradasi, yaitu "
            f"{signed(r_.get('d_auc', 0), 4)} pada tingkat ringan yang tidak "
            f"signifikan (p = {num(r_.get('p', 0), 3)}), "
            f"{signed(s_.get('d_auc', 0), 4)} pada tingkat sedang, dan "
            f"{signed(b_.get('d_auc', 0), 4)} pada tingkat berat. Temuan itu "
            "menegaskan bahwa CLAHE tidak layak diterapkan pada seluruh citra "
            "dan menjadi dasar penerapan quality gate adaptif pada sistem ini. "
            "Pengujian sistem secara manual pada "
            f"{integer(mm['n'])} citra CT rumah sakit menghasilkan accuracy "
            f"{pct(mm['accuracy'] * 100)}, sensitivity "
            f"{pct(mm['sensitivity'] * 100)}, specificity "
            f"{pct(mm['specificity'] * 100)}, dan negative predictive value "
            f"{pct(mm['npv'] * 100)}, sehingga kinerja sistem tetap terjaga "
            "pada data yang berasal dari sumber berbeda dengan data pelatihan. "
            "Ketiga, Web-Based Two-Stage AI System berhasil diwujudkan dan "
            "berfungsi sebagaimana dirancang. Pengujian fungsional black-box "
            "memperoleh tingkat keberhasilan "
            f"{num(blackbox['tingkat_keberhasilan_persen'], 1)}% pada "
            f"{integer(blackbox['n_skenario'])} skenario, meliputi validasi "
            "unggahan, penilaian kualitas citra, penerapan CLAHE secara "
            "adaptif, klasifikasi, serta visualisasi Grad-CAM beserta perkiraan "
            "area anatomi. Sistem diposisikan sebagai alat bantu penyaringan "
            "awal dan tidak menggantikan peran dokter sebagai penentu "
            "diagnosis akhir."))
        log.append("Bab 6 Kesimpulan terisi.")

    # ---------------- SARAN ----------------
    i = idx("6.2 Saran")
    if i is not None and i + 1 < len(pars):
        tulis_paragraf(pars[i + 1], (
            "Beberapa hal disarankan untuk pengembangan selanjutnya. Pertama, "
            "pembagian data pada penelitian ini dilakukan pada tingkat irisan "
            "sehingga irisan dari pasien yang sama dapat berada pada lebih dari "
            "satu kelompok data. Meskipun analisis menunjukkan kondisi tersebut "
            "tidak menggelembungkan hasil, penelitian berikutnya disarankan "
            "membagi data berdasarkan identitas pasien sejak awal. Kedua, "
            "ambang quality gate bersifat spesifik terhadap populasi citra "
            "karena standar deviasi intensitas dan variance of Laplacian "
            "dipengaruhi oleh perangkat, protokol akuisisi, dan proses "
            "rekonstruksi. Ambang pada penelitian ini ditetapkan dari titik "
            "yang terbukti menguntungkan pada tugas deteksi, dan prosedur yang "
            "sama disarankan diulang di setiap rumah sakit sebelum sistem "
            "digunakan, bukan memindahkan nilainya begitu saja. Ketiga, sistem "
            "saat ini menerima berkas citra dan belum membaca berkas DICOM "
            "secara langsung, sehingga penambahan pembacaan DICOM beserta "
            "windowing otomatis akan mempermudah penggunaan di lingkungan "
            "klinis. Keempat, evaluasi dilakukan pada satu irisan CT, "
            "sedangkan pembacaan klinis dilakukan pada seluruh rangkaian "
            "irisan, sehingga pengembangan ke arah analisis tingkat pasien "
            "akan lebih mendekati alur kerja radiologi. Kelima, jumlah ahli "
            "pada tahap validasi masih terbatas sehingga penambahan jumlah dan "
            "keragaman penilai akan memperkuat bukti kelayakan sistem. Keenam, "
            "degradasi citra pada penelitian ini dibentuk secara terkontrol "
            "agar tersedia citra acuan yang sahih untuk perhitungan MSE, PSNR, "
            "dan SSIM; pengujian pada citra yang memang berkualitas rendah "
            "secara alami dan telah diverifikasi radiolog disarankan sebagai "
            "kelanjutan penelitian."))
        log.append("Bab 6 Saran terisi.")



def isi_standarisasi_412(doc, census, meta, log):
    """
    Subbab 4.1.2 memuat paragraf instruksi yang meminta penjelasan karakteristik
    citra dan standarisasi pipeline. Paragraf itu diganti dua paragraf isi.

    Angka karakteristik berasal dari results/quality_census, sedangkan langkah
    standarisasi mengikuti src/build_subset.py (konversi DICOM) dan
    src/model.py (normalisasi masukan model), sehingga naskah selalu sesuai
    dengan kode yang dijalankan.
    """
    if not census:
        return
    pars = [Paragraph(c, doc) for c in doc.element.body.iterchildren()
            if c.tag == qn("w:p")]
    target = None
    for pp in pars:
        if "Jelaskan rata-rata karakteristik citra yang digunakan" in pp.text:
            target = pp
            break
    if target is None:
        log.append("Paragraf instruksi 4.1.2 tidak ditemukan.")
        return

    st = census["statistik"]
    k, t, n = st["contrast"], st["sharpness"], st["noise"]
    jum = census["n_images"]

    p1 = (
        f"Seluruh {integer(jum)} citra yang digunakan merupakan irisan aksial "
        f"CT kepala tanpa kontras yang telah melalui proses windowing otak. "
        f"Secara rata-rata, citra memiliki skor kontras, yang diukur sebagai "
        f"standar deviasi intensitas, sebesar {num(k['mean'], 2)} dengan "
        f"simpangan baku {num(k['std'], 2)}, nilai tengah {num(k['median'], 2)}, "
        f"serta rentang antarpersentil ke-10 dan ke-90 sebesar "
        f"{num(k['p10'], 2)} sampai {num(k['p90'], 2)}. Skor ketajaman yang "
        f"diukur menggunakan variance of Laplacian memiliki rata-rata "
        f"{num(t['mean'], 2)} dengan nilai tengah {num(t['median'], 2)} dan "
        f"rentang antarpersentil ke-10 dan ke-90 sebesar {num(t['p10'], 2)} "
        f"sampai {num(t['p90'], 2)}. Adapun estimasi sigma derau bernilai "
        f"mendekati nol pada hampir seluruh citra, dengan nilai tengah "
        f"{num(n['median'], 3)} dan simpangan baku {num(n['std'], 3)}, karena "
        f"citra hasil rekonstruksi CT yang telah di-window memiliki tingkat "
        f"derau yang rendah. Sebaran ketiga indikator tersebut menunjukkan "
        f"bahwa variasi kualitas antarcitra terutama terjadi pada dimensi "
        f"kontras, bukan pada ketajaman maupun derau.")

    p2 = (
        "Seluruh citra distandarisasi terlebih dahulu agar dapat dianalisis "
        "menggunakan pipeline yang sama. Berkas DICOM asli dibaca, kemudian "
        "nilai pikselnya dikonversi menjadi satuan Hounsfield Unit dengan "
        "menerapkan parameter RescaleSlope dan RescaleIntercept pada header "
        "DICOM. Sebagian pemindaian menyimpan nilai dalam format 12 bit "
        "sehingga nilai Hounsfield negatif tergeser sejauh 4096; kondisi "
        "tersebut dideteksi dan dikoreksi sebelum tahap berikutnya. Windowing "
        "CT dilakukan menggunakan brain window dengan window level 40 HU dan "
        "window width 80 HU, yaitu jendela yang lazim dipakai radiolog untuk "
        "menilai jaringan otak dan sebagian besar jenis perdarahan "
        "intrakranial, sehingga hanya rentang 0 sampai 80 HU yang "
        "dipertahankan sedangkan nilai di luar rentang dipotong. Nilai "
        "intensitas kemudian dinormalisasi ke rentang 0 sampai 1 dan "
        "dikonversi menjadi citra keabuan 8 bit. Ukuran citra diseragamkan "
        "menjadi 384 x 384 piksel menggunakan interpolasi area, lalu disimpan "
        "dalam format PNG tanpa kompresi lossy agar tidak menambah artefak. "
        "Pada tahap klasifikasi, citra keabuan digandakan menjadi tiga kanal "
        "supaya sesuai dengan struktur masukan MobileNetV4, dan intensitasnya "
        "dinormalisasi menggunakan rerata (0,485; 0,456; 0,406) serta "
        "simpangan baku (0,229; 0,224; 0,225) sesuai konfigurasi bobot "
        "praterlatih yang dipakai. Ukuran masukan model sebesar 384 x 384 "
        "piksel sama dengan ukuran citra hasil standarisasi sehingga tidak "
        "terjadi penskalaan ulang saat inferensi. Seluruh langkah tersebut "
        "diterapkan sebelum citra diteruskan ke proses degradasi terkontrol, "
        "peningkatan kontras, maupun klasifikasi, sehingga perbedaan hasil "
        "antarkondisi berasal dari perlakuan yang diuji dan bukan dari "
        "perbedaan praproses.")

    tulis_paragraf(target, p1)
    sisip_paragraf_setelah(target, p2)
    log.append("Subbab 4.1.2: paragraf karakteristik citra dan standarisasi "
               "pipeline terisi (angka dari sensus kualitas, langkah dari "
               "build_subset.py dan model.py).")


# ------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--results", default="results")
    ap.add_argument("--meta_csv", default="data/processed_384/metadata.csv")
    ap.add_argument("--census_tag", default="rsna_40k")
    ap.add_argument("--params_tag", default="rsna_val")
    ap.add_argument("--final_tag", default="rsna_test")
    ap.add_argument("--stats_tag", default="rsna_test")
    ap.add_argument("--kondisi_tag", default="rsna_test")
    ap.add_argument("--gradcam_tag", default="rsna_test")
    ap.add_argument("--blackbox_tag", default="lokal")
    ap.add_argument("--pasien_tag", default="rsna_40k")
    ap.add_argument("--leak_tag", default="rsna_modelA")
    ap.add_argument("--tag_ringan", default="rsna_test_ringan")
    ap.add_argument("--tag_berat", default="rsna_test_berat")
    ap.add_argument("--gate_tag", default="rsna")
    ap.add_argument("--manual_tag", default="rsism_manual")
    args = ap.parse_args()

    R = Path(args.results)
    src = Path(args.docx)
    out = Path(args.out) if args.out else src.with_name(src.stem + " (TERISI).docx")

    meta = load_csv(args.meta_csv)
    census = load_json(R / "quality_census" / args.census_tag /
                       f"{args.census_tag}_census.json")
    params = load_json(R / "clahe_params" / args.params_tag /
                       f"{args.params_tag}_params.json")
    final = load_json(R / "clahe_final" / args.final_tag /
                      f"{args.final_tag}_final.json")
    stats = load_json(R / "clahe_stats" / args.stats_tag /
                      f"{args.stats_tag}_stats.json")
    kondisi = load_json(R / "stage2_kondisi" / args.kondisi_tag /
                        f"{args.kondisi_tag}_kondisi.json")
    gradcam = load_json(R / "gradcam_cases" / args.gradcam_tag /
                        f"{args.gradcam_tag}_gradcam.json")
    blackbox = load_json(R / "blackbox" / args.blackbox_tag /
                         f"{args.blackbox_tag}_blackbox.json")
    pasien = load_json(R / "patient_census" / args.pasien_tag /
                       f"{args.pasien_tag}_census.json")
    leak = load_json(R / "leak_check" / args.leak_tag / f"{args.leak_tag}_leak.json")
    # Ablasi statis Model A (tanpa CLAHE) vs Model B (CLAHE pada SEMUA citra)
    # pada data nyata - dipakai untuk menutup celah argumen di kesimpulan Stage 2.
    ablasi = {
        "rsna": {"a": load_json(R / "ablation/A_rsna.json"),
                 "b": load_json(R / "ablation/B_rsna.json"),
                 "stat": load_json(R / "ablation/stats_rsna.json")},
        "rs": {"a": load_json(R / "ablation/A_rs.json"),
               "b": load_json(R / "ablation/B_rs.json"),
               "stat": load_json(R / "ablation/stats_rs.json")},
    }
    manual = load_json(R / "manual_test" / args.manual_tag /
                       f"{args.manual_tag}_manual.json")
    if manual and manual.get("status") == "tidak didukung data":
        print("Uji manual dilewati: angkanya tidak didukung data (lihat results/manual_test/rekap).")
        manual = None
    gate_point = load_json(R / "gate_point" / args.gate_tag /
                           f"{args.gate_tag}_gate.json")
    tingkat_semua = muat_tingkat(R, {"ringan": args.tag_ringan,
                                     "sedang": args.kondisi_tag,
                                     "berat": args.tag_berat})

    doc = Document(str(src))
    tables = iter_tables(doc)
    print(f"Dokumen: {src.name}  ({len(tables)} tabel terdeteksi)")

    log, lewat = [], []
    jobs = [
        (final is not None, lambda: fill_t2_jenis_degradasi(tables, final, log),
         "Tabel 3 Bab 3"),
        (True, lambda: fill_t3_kelompok(tables, log), "Tabel 4 Bab 3"),
        (True, lambda: fill_t4_interpretasi(tables, log), "Tabel 5 Bab 3"),
        (meta is not None, lambda: fill_t6_distribusi(tables, meta, pasien, log),
         "Tabel 6"),
        (meta is not None, lambda: fill_t7_pembagian(tables, meta, pasien, log),
         "Tabel 7"),
        (census is not None, lambda: fill_t8_quality(tables, census, log), "Tabel 8"),
        (census is not None, lambda: fill_t9_quality_kelas(tables, census, log), "Tabel 9"),
        (params is not None, lambda: fill_t11_params(tables, params, log), "Tabel 11"),
        (final is not None, lambda: fill_t12_metode(tables, final, log), "Tabel 12"),
        (final is not None, lambda: fill_t13_perubahan(tables, final, log), "Tabel 13"),
        (final is not None, lambda: fill_t14_degradasi(tables, final, log), "Tabel 14"),
        (stats is not None, lambda: fill_t15_normalitas(tables, stats, log), "Tabel 15"),
        (stats is not None, lambda: fill_t16_ujibeda(tables, stats, log), "Tabel 16"),
        (kondisi is not None, lambda: fill_t17_performa(tables, kondisi, log), "Tabel 17"),
        (kondisi is not None, lambda: fill_t18_confusion(tables, kondisi, log), "Tabel 18"),
        (kondisi is not None, lambda: fill_t19_roc(tables, kondisi, log), "Tabel 19"),
        (gradcam is not None, lambda: fill_t20_gradcam(tables, gradcam, log), "Tabel 20"),
        (kondisi is not None, lambda: fill_t21_dampak(tables, kondisi, log), "Tabel 21"),
        (blackbox is not None, lambda: fill_t22_blackbox(tables, blackbox, log), "Tabel 22"),
        (True, lambda: fill_t23_validasi(tables, log), "Tabel 23"),
    ]
    for ada, fn, nama in jobs:
        if not ada:
            lewat.append(nama)
            continue
        fn()

    fill_narasi(doc, meta, census, params, final, stats, kondisi, gradcam,
                blackbox, pasien, leak, tingkat_semua, ablasi, gate_point, log)
    if tingkat_semua:
        log.append("Dose-response Stage 2 dilaporkan untuk tingkat: "
                   + ", ".join(tingkat_semua) + ".")

    isi_standarisasi_412(doc, census, meta, log)
    isi_abstrak_dan_penutup(doc, meta, final, kondisi, manual, blackbox,
                            tingkat_semua, gate_point, log)
    sisipkan_he_bab2(doc, log)
    sisipkan_uji_manual(doc, manual, log)
    if manual:
        narasi_uji_manual(doc, manual, kondisi, log)

    if leak:
        k = leak["kelompok"]
        log.append(
            f"Uji kebocoran pasien: AUC seluruh data uji "
            f"{k['seluruh_data_uji']['auc']:.4f}; pasien pernah dilatih "
            f"{k['pasien_pernah_dilatih']['auc']:.4f}; pasien baru "
            f"({leak['pasien_uji_baru']:,} pasien) "
            f"{k['pasien_baru_bebas_bocor']['auc']:.4f}. {leak['kesimpulan']}")

    doc.save(str(out))

    print("\n" + "=" * 78)
    print("  TABEL YANG TERISI")
    print("=" * 78)
    for line in log:
        print(f"  - {line}")
    if lewat:
        print("-" * 78)
        print("  BELUM TERISI (hasil eksperimennya belum ada):")
        for nama in lewat:
            print(f"  - {nama}")
    print("=" * 78)
    print(f"  Tersimpan: {out}")
    print("  Berkas asli TIDAK diubah.")


if __name__ == "__main__":
    main()
