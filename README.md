# Synapse

**Web-Based Two-Stage AI System Berbasis CLAHE dan MobileNetV4 untuk Peningkatan Kontras dan Deteksi Perdarahan Intrakranial pada Citra CT Scan Otak Berkualitas Rendah**

Repositori ini memuat kode, skrip pengujian, dan seluruh berkas hasil pengukuran
untuk penelitian di atas. Repositori ini menjadi lampiran terbuka dari laporan
penelitian, sehingga setiap angka yang dikutip pada naskah dapat ditelusuri ke
berkas asalnya.

- Antarmuka: [synapseamq2026.com](https://synapseamq2026.com)
- Layanan API: [nathong-synapse-backend.hf.space](https://nathong-synapse-backend.hf.space)

---

## Ketersediaan data

**Repositori ini tidak memuat citra CT scan apa pun dari rumah sakit.**

| Sumber data | Disertakan? | Alasan |
|---|---|---|
| CT scan RS Hj. Siti Muniroh | Tidak | Data pasien; publikasi memerlukan persetujuan pasien dan rumah sakit |
| RSNA Intracranial Hemorrhage Detection (Kaggle, 2019) | Tidak | Mengikuti ketentuan lisensi penyelenggara yang melarang redistribusi |
| Hasil pengukuran (CSV/JSON), grafik, kode | Ya | Tidak memuat data pribadi |

Yang tersedia di sini adalah **hasil agregat dan turunannya**: metrik per
kondisi, hasil uji statistik, probabilitas prediksi (`.npz`), serta grafik.
Beberapa citra ditampilkan sebagai ilustrasi pada gambar laporan
(`gambar_laporan/`) dan panel Grad-CAM; jumlahnya terbatas dan seluruhnya
berasal dari RSNA, dipakai sebagaimana lazimnya gambar dalam publikasi ilmiah.

Untuk menjalankan ulang seluruh pipeline, dataset RSNA perlu diunduh sendiri
dari Kaggle, lalu diproses menggunakan `src/build_subset.py`.

---

## Arsitektur sistem

```
Unggah citra CT
      │
      ▼
┌──────────────────────────────────────────┐
│ Stage 1 - Penilaian kualitas citra       │
│   ketajaman : variance of Laplacian      │
│   kontras   : standar deviasi intensitas │
│   derau     : MAD-wavelet                │
└──────────────────────────────────────────┘
      │
      ├── kontras ≥ 72,2 dan ketajaman ≥ 255 ─► Model A (tanpa CLAHE)
      │
      └── salah satunya kurang ──► CLAHE ────► Model B (kalibrasi Platt)
                             clip 2,0
                             tile 8×8
      │
      ▼
┌──────────────────────────────────────────┐
│ Stage 2 - Klasifikasi biner              │
│   MobileNetV4-Hybrid-Large @ 384 px      │
│   keluaran: Perdarahan / Tidak Perdarahan│
└──────────────────────────────────────────┘
      │
      ▼
Hasil + probabilitas + Grad-CAM + perkiraan area anatomi
```

### Ambang quality gate

Nilainya ditetapkan berbasis data, bukan dipilih secara sembarang
(lihat `src/quality_gate.py` dan `calibrate_quality_gate.py`):

| Parameter | Nilai | Dasar penetapan |
|---|---|---|
| Ketajaman | 255,0 | persentil ke-10 dari 604 citra klinis RS |
| Kontras | 72,2 | dikunci dari 1.318 pasien validasi (keuntungan Model B tidak signifikan) |
| Derau | 1,8532 | kalibrasi MAD-wavelet pada citra RS |

Gate yang sama dipakai di ketiga mode. Mode Tunggal menyarankan jalurnya dan pengguna
yang memilih; mode Bulk dan Per Pasien memilih jalur otomatis untuk setiap irisan.

### Mode Per Pasien

Menerima satu seri CT (20–60 irisan PNG/JPG 8-bit, jendela otak WL 40/WW 80) dan
menandai pasien bila **minimal 3 irisan positif**. Konfigurasinya terkunci di
`results/patient_eval/KUNCI.json`: gate kontras 72,2,
ketajaman 255, ambang Model A 0,5 dan Model B 0,3107. Setiap irisan positif ditampilkan
bersama Grad-CAM, termasuk bila pasiennya tidak ditandai.

Pada 1.319 pasien RSNA (126 positif): sensitivitas 88,9%, spesifisitas 79,3%,
PPV 31,2%, NPV 98,5%. Model B saja memberi spesifisitas lebih tinggi (82,0%)
dengan sensitivitas yang sama. Data uji ini sudah ditutup. Seri yang diuji berisi 24–55 irisan;
untuk 20–23 dan 56–60 irisan web memberi peringatan.
DICOM belum didukung.

Di RSISM, ke-39 pasien perdarahan ditandai. Di RSUD SMC, 12 dari 12 pasien perdarahan
ditandai, tetapi 13 dari 31 pasien nonperdarahan juga ikut ditandai. Sebanyak 41 dari 43
seri SMC hanya berisi 18-19 irisan, di bawah batas minimal 20 irisan pada website,
sehingga hasil ini bukan kinerja website.

Uji lokal: jalankan backend di port 8000, sajikan `index.html` dari localhost, lalu
buka dengan `?api=8000`. Cek kesesuaian dengan evaluasi (pasien validasi saja):
`py src/cek_web_per_pasien.py --simpan FOLDER`.

---

## Hasil utama

### Model tanpa CLAHE pada data uji RSNA (n = 6.000)

| Metrik | Nilai |
|---|---|
| AUC | 0,9656 |
| Accuracy | 0,9032 |
| Sensitivity | 0,9120 |
| Specificity | 0,8943 |
| F1-score | 0,9040 |

Berkas: `results/final_eval/metrics.json`

### Pengaruh CLAHE pada citra terdegradasi

| Kondisi | AUC | Sensitivity |
|---|---|---|
| Citra berkualitas baik | 0,9591 | 0,8775 |
| Citra rendah tanpa CLAHE | 0,9313 | 0,8162 |
| Citra rendah setelah CLAHE | 0,9491 | 0,8523 |

Berkas: `results/stage2_kondisi/rsna_test_lokal/`

### Mengapa CLAHE tidak diterapkan pada semua citra

Ketika CLAHE dipaksakan pada seluruh citra nyata tanpa melalui quality gate,
manfaatnya hilang:

| Data | Tanpa CLAHE | Dengan CLAHE | Selisih |
|---|---|---|---|
| RSNA (uji) | 0,9656 | 0,9627 | −0,0029 (p = 0,0500) |
| RS lokal (n = 604) | 0,9151 | 0,9261 | +0,0110 (p = 0,3470) |

Manfaat CLAHE baru bermakna ketika penurunan kontras cukup berat, yaitu +0,0326
pada AUC. Temuan inilah yang mendasari rancangan dua tahap.

Berkas: `results/ablation/`

---

## Struktur repositori

```
synapse/
├── src/
│   ├── quality_gate.py            penilaian kualitas + ambang
│   ├── degrade.py                 degradasi terkendali & metrik kualitas
│   ├── build_subset.py            DICOM → PNG (windowing otak WL 40 / WW 80)
│   ├── dataset.py  model.py  train.py  evaluate.py
│   ├── clahe_param_sweep.py       pencarian clip limit & tile
│   ├── clahe_final_eval.py        evaluasi akhir CLAHE
│   ├── clahe_stats.py             uji normalitas & uji beda berpasangan
│   ├── blackbox_test.py           pengujian black-box
│   └── plot_*.py                  grafik untuk laporan
├── results/                       seluruh berkas hasil pengukuran
├── gambar_laporan/                gambar siap tempel untuk naskah
├── deploy_model/app.py            layanan FastAPI
├── index.html                     antarmuka web
└── calibrate_quality_gate.py      kalibrasi ambang berbasis data
```

---

## Menjalankan ulang

```bash
python -m venv venv && venv/Scripts/activate
pip install -r requirements.txt

# 1. Siapkan citra dari DICOM RSNA
python src/build_subset.py --help

# 2. Cari parameter CLAHE terbaik
python src/clahe_param_sweep.py --help

# 3. Evaluasi akhir CLAHE
python src/clahe_final_eval.py --help

# 4. Uji statistik berpasangan
python src/clahe_stats.py --help
```

Setiap skrip menuliskan hasilnya ke `results/<nama>/` dalam bentuk CSV dan JSON,
sehingga angka pada laporan dapat dicocokkan langsung dengan berkas keluarannya.

---

## Batasan

- Sistem merupakan prototipe penelitian, **bukan alat diagnosis**, dan tidak
  ditujukan untuk menggantikan dokter maupun radiolog.
- Grad-CAM dipakai sebagai alat interpretasi, bukan segmentasi lesi maupun
  penentu lokasi perdarahan.
- Dataset RSNA hanya memiliki label pada tingkat citra, tanpa anotasi lokasi
  lesi, sehingga keluaran Grad-CAM tidak dapat divalidasi terhadap anotasi ahli.
- Degradasi terkendali yang diuji hanya berupa penurunan kontras lokal.

---

## Penulis

Nathan Arrahman Illia dan Balqis Zalfahira Adenda Arbi
SMA Al Muttaqin Tasikmalaya, 2026

thank u claude
