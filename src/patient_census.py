r"""
patient_census.py - Sensus PASIEN untuk Tabel "Distribusi Kelas Dataset" dan
"Pembagian Data Latih, Validasi, dan Uji".

Kenapa perlu:
  metadata.csv hasil build_subset.py hanya menyimpan nama berkas per SLICE.
  Identitas pasien ada di header DICOM RSNA (tag PatientID), bukan di CSV
  label. Script ini membaca header DICOM (TANPA memuat piksel, jadi cepat)
  untuk tiap slice pada subset, lalu:

    1. menghitung jumlah PASIEN unik per kelas dan per kelompok data,
    2. MEMERIKSA KEBOCORAN ANTARKELOMPOK: apakah ada pasien yang slice-nya
       muncul di lebih dari satu kelompok (latih/validasi/uji).

  Poin (2) penting dan harus dilaporkan apa adanya: build_subset.py membagi
  data secara ACAK PER SLICE, bukan per pasien. Kalau ternyata ada pasien yang
  muncul di dua kelompok, klaim "pembagian berdasarkan pasien" pada laporan
  tidak dapat dipertahankan dan hasil uji berpotensi optimistis.

  Script ini JUGA dapat membuat ulang pembagian data BERDASARKAN PASIEN
  (--rebuild_split), menghasilkan metadata baru yang bebas kebocoran.

Untuk dataset RS lokal, kolom pasien sudah tersedia (patient_anon) sehingga
DICOM tidak perlu dibaca - cukup pakai --patient_col.

Keluaran (results/patient_census/<tag>/):
  <tag>_slice_patient.csv  - peta slice -> pasien (rahasia, jangan disebar)
  <tag>_census.json        - rekap jumlah pasien + laporan kebocoran
  metadata_patientsplit.csv- (opsional) pembagian ulang berbasis pasien

Contoh RSNA:
  py src/patient_census.py --csv data/processed_384/metadata.csv ^
      --dicom_dir "F:/rsna_data/rsna-intracranial-hemorrhage-detection/stage_2_train" ^
      --tag rsna_40k

Contoh RS lokal (tanpa DICOM):
  py src/patient_census.py --csv "F:/CT SCAN ONLY/DATASET_RS/labels.csv" ^
      --patient_col patient_anon --tag rs_local
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm


def patient_from_dicom(dcm_path):
    """Baca PatientID dari header DICOM tanpa memuat data piksel."""
    import pydicom
    try:
        ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True,
                             specific_tags=["PatientID", "StudyInstanceUID",
                                            "SeriesInstanceUID"])
        return {"patient": str(getattr(ds, "PatientID", "") or ""),
                "study": str(getattr(ds, "StudyInstanceUID", "") or ""),
                "series": str(getattr(ds, "SeriesInstanceUID", "") or "")}
    except Exception:
        return {"patient": "", "study": "", "series": ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--dicom_dir", default=None,
                    help="Folder .dcm RSNA. Wajib kalau --patient_col tidak dipakai.")
    ap.add_argument("--patient_col", default=None,
                    help="Nama kolom pasien kalau CSV sudah memuatnya.")
    ap.add_argument("--rebuild_split", action="store_true",
                    help="Buat metadata baru dengan pembagian BERBASIS PASIEN.")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15],
                    help="Proporsi latih/validasi/uji untuk --rebuild_split.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/patient_census")
    args = ap.parse_args()

    df = pd.read_csv(args.csv).copy()
    if "split" not in df.columns:
        df["split"] = "all"

    # ---------- petakan slice -> pasien ----------
    if args.patient_col:
        if args.patient_col not in df.columns:
            raise SystemExit(f"Kolom '{args.patient_col}' tidak ada di {args.csv}")
        df["patient"] = df[args.patient_col].astype(str)
        sumber = f"kolom '{args.patient_col}' pada CSV"
    else:
        if not args.dicom_dir:
            raise SystemExit("Butuh --dicom_dir atau --patient_col.")
        ddir = Path(args.dicom_dir)
        if not ddir.exists():
            raise SystemExit(f"Folder DICOM tidak ditemukan: {ddir}")
        print(f"Membaca header DICOM untuk {len(df):,} slice dari {ddir} ...")
        pats, studies, series, missing = [], [], [], 0
        for fn in tqdm(df["filename"], total=len(df), desc="Header DICOM"):
            sop = Path(str(fn)).stem
            p = ddir / f"{sop}.dcm"
            if not p.exists():
                pats.append(""); studies.append(""); series.append("")
                missing += 1
                continue
            info = patient_from_dicom(p)
            pats.append(info["patient"])
            studies.append(info["study"])
            series.append(info["series"])
        df["patient"] = pats
        df["study"] = studies
        df["series"] = series
        sumber = f"header DICOM (PatientID) di {ddir}"
        if missing:
            print(f"  PERINGATAN: {missing} berkas DICOM tidak ditemukan.")

    known = df[df["patient"].astype(str).str.len() > 0].copy()
    n_unknown = len(df) - len(known)

    # ---------- rekap ----------
    per_kelas = {}
    for lab, nama in [(1, "perdarahan"), (0, "non_perdarahan")]:
        sub = known[known["label"] == lab]
        per_kelas[nama] = {"jumlah_citra": int(len(sub)),
                           "jumlah_pasien": int(sub["patient"].nunique())}
    per_split = {}
    for sp in ["train", "val", "test", "all"]:
        sub = known[known["split"] == sp]
        if len(sub) == 0:
            continue
        per_split[sp] = {
            "jumlah_citra": int(len(sub)),
            "jumlah_pasien": int(sub["patient"].nunique()),
            "citra_perdarahan": int((sub["label"] == 1).sum()),
            "citra_non_perdarahan": int((sub["label"] == 0).sum()),
            "proporsi_persen": round(100.0 * len(sub) / len(known), 2),
        }

    # ---------- pemeriksaan kebocoran ----------
    splits = [s for s in ["train", "val", "test"] if s in per_split]
    sets = {s: set(known[known["split"] == s]["patient"]) for s in splits}
    bocor = {}
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            inter = sets[a] & sets[b]
            n_slice = int(len(known[(known["split"] == b)
                                    & (known["patient"].isin(inter))]))
            bocor[f"{a}_vs_{b}"] = {"pasien_beririsan": len(inter),
                                    f"slice_{b}_dari_pasien_beririsan": n_slice}
    total_pasien = int(known["patient"].nunique())
    ada_bocor = any(v["pasien_beririsan"] > 0 for v in bocor.values())

    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = [c for c in ["filename", "label", "split", "patient", "study", "series"]
            if c in df.columns]
    df[keep].to_csv(out_dir / f"{args.tag}_slice_patient.csv", index=False)

    payload = {
        "tag": args.tag, "csv": args.csv, "sumber_identitas_pasien": sumber,
        "jumlah_citra": int(len(df)),
        "citra_tanpa_identitas_pasien": int(n_unknown),
        "jumlah_pasien_unik": total_pasien,
        "per_kelas": per_kelas, "per_kelompok_data": per_split,
        "pemeriksaan_kebocoran": bocor,
        "ada_kebocoran_pasien": bool(ada_bocor),
        "catatan": ("Pembagian data pada metadata ini dilakukan per SLICE secara "
                    "acak. Kalau 'ada_kebocoran_pasien' bernilai true, slice dari "
                    "pasien yang sama muncul di lebih dari satu kelompok sehingga "
                    "klaim pembagian berbasis pasien TIDAK dapat dipertahankan."),
    }

    # ---------- pembagian ulang berbasis pasien ----------
    if args.rebuild_split and total_pasien > 0:
        import numpy as np
        rng = np.random.default_rng(args.seed)
        # kelas pasien = mayoritas label slice-nya, supaya stratifikasi wajar
        pk = (known.groupby("patient")["label"].mean() >= 0.5).astype(int)
        new_split = {}
        for cls in [0, 1]:
            pids = pk[pk == cls].index.to_numpy()
            rng.shuffle(pids)
            n = len(pids)
            n_tr = int(round(args.ratios[0] * n))
            n_va = int(round(args.ratios[1] * n))
            for pid in pids[:n_tr]:
                new_split[pid] = "train"
            for pid in pids[n_tr:n_tr + n_va]:
                new_split[pid] = "val"
            for pid in pids[n_tr + n_va:]:
                new_split[pid] = "test"
        rebuilt = known.copy()
        rebuilt["split"] = rebuilt["patient"].map(new_split)
        cols = [c for c in ["filename", "label", "split"] if c in rebuilt.columns]
        path = out_dir / "metadata_patientsplit.csv"
        rebuilt[cols].to_csv(path, index=False)
        payload["pembagian_ulang_berbasis_pasien"] = {
            "berkas": str(path),
            "rasio_pasien": args.ratios,
            "per_kelompok": {
                s: {"jumlah_citra": int((rebuilt.split == s).sum()),
                    "jumlah_pasien": int(rebuilt[rebuilt.split == s]["patient"].nunique()),
                    "citra_perdarahan": int(((rebuilt.split == s)
                                             & (rebuilt.label == 1)).sum()),
                    "citra_non_perdarahan": int(((rebuilt.split == s)
                                                 & (rebuilt.label == 0)).sum())}
                for s in ["train", "val", "test"]},
        }
        print(f"\nPembagian ulang berbasis pasien -> {path}")

    (out_dir / f"{args.tag}_census.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------- cetak ----------
    print("\n" + "=" * 82)
    print(f"  SENSUS PASIEN  [{args.tag}]")
    print("=" * 82)
    print(f"  Sumber identitas pasien : {sumber}")
    print(f"  Jumlah citra            : {len(df):,}")
    print(f"  Jumlah pasien unik      : {total_pasien:,}")
    if n_unknown:
        print(f"  Citra tanpa identitas   : {n_unknown:,}")
    print("-" * 82)
    print(f"  {'Kelas':<20}{'Jumlah citra':>16}{'Jumlah pasien':>16}")
    for nama, d in per_kelas.items():
        print(f"  {nama:<20}{d['jumlah_citra']:>16,}{d['jumlah_pasien']:>16,}")
    print("-" * 82)
    print(f"  {'Kelompok':<12}{'Proporsi':>10}{'Pasien':>10}{'ICH':>10}"
          f"{'Non-ICH':>10}{'Total':>10}")
    for sp, d in per_split.items():
        print(f"  {sp:<12}{d['proporsi_persen']:>9.2f}%{d['jumlah_pasien']:>10,}"
              f"{d['citra_perdarahan']:>10,}{d['citra_non_perdarahan']:>10,}"
              f"{d['jumlah_citra']:>10,}")
    print("-" * 82)
    print("  PEMERIKSAAN KEBOCORAN PASIEN ANTARKELOMPOK")
    for k, v in bocor.items():
        print(f"    {k:<16} pasien beririsan: {v['pasien_beririsan']:,}")
    if ada_bocor:
        print("\n  >> ADA KEBOCORAN: pasien yang sama muncul di lebih dari satu")
        print("     kelompok. Klaim 'pembagian berdasarkan pasien' pada laporan")
        print("     TIDAK dapat dipertahankan untuk metadata ini.")
        print("     Jalankan ulang dengan --rebuild_split lalu latih ulang model")
        print("     kalau ingin klaim tersebut valid.")
    else:
        print("\n  >> Tidak ada pasien yang beririsan antarkelompok.")
    print("=" * 82)
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
