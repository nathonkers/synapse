"""
Quality gate untuk citra CT scan otak.
Menentukan apakah citra "kualitas memadai" (lewati CLAHE) atau
"kualitas rendah" (sarankan enhancement CLAHE dulu).

Dua metrik:
  1. Variance of Laplacian -> ketajaman (rendah = buram)
     (Pech-Pacheco et al., 2000)
  2. Standar deviasi       -> kontras   (rendah = pucat/foggy)
     (Gonzalez & Woods, Digital Image Processing)

THRESHOLD DIKALIBRASI DARI DATA (bukan tebakan):
  Diukur dari distribusi 604 citra CT klinis nyata (RS lokal).
  Threshold ditetapkan pada PERSENTIL KE-10 dari distribusi tiap metrik,
  divalidasi secara visual: citra di bawah ambang menunjukkan penurunan
  kontras/ketajaman yang teramati, sementara citra di atas ambang
  memiliki kualitas diagnostik memadai.
  (Pendekatan threshold berbasis persentil distribusi; lih. praktik umum
   deteksi kualitas citra. Persentil 10 dipilih secara empiris + validasi visual.)

  Distribusi 604 citra: blur p10=255, kontras p10=81.
  Pada threshold ini ~20% citra ter-flag sebagai kualitas rendah.

  3. Sigma noise            -> tingkat derau (tinggi = ber-noise)
     Estimator MAD-wavelet (Donoho & Johnstone, 1994): median absolute
     deviation pada subband diagonal Haar, sigma = median(|HH|)/0,6745.

     KENAPA BUKAN IMMERKAER (1996): estimator Immerkaer memakai RATA-RATA
     respons kernel, sehingga ikut membesar oleh detail anatomi berfrekuensi
     tinggi. Pada kalibrasi 300 citra CT berkualitas baik
     (results/noise_calib/rsna) estimator itu berkorelasi +0,96 dengan
     ketajaman dan nilainya pada citra bersih paling tajam (9,85) TUMPANG
     TINDIH dengan citra ber-noise sigma 10 (minimum 5,86) - artinya citra
     terbaik justru salah ditandai sebagai ber-noise. Estimator MAD memakai
     MEDIAN yang robust terhadap tepi, berkorelasi 0,00 dengan ketajaman,
     dan memisahkan citra bersih dari citra ber-noise secara sempurna
     (AUC 1,0000).

     AMBANG NOISE = 1,8532, dikalibrasi pada 300 citra CT klinis RS lokal
     (results/noise_calib/rs_local) sehingga BERASAL DARI POPULASI YANG SAMA
     dengan ambang blur & kontras di atas. Nilainya adalah titik tengah celah
     kosong antara nilai maksimum citra bersih dan nilai minimum citra
     ber-noise sigma 5. Pada populasi itu estimator MAD memisahkan citra
     bersih dari citra ber-noise secara sempurna (AUC 1,0000) dengan korelasi
     terhadap ketajaman hanya -0,04.
     Jalankan src/calibrate_noise.py untuk mengkalibrasi ulang.

CATATAN PENTING soal peran tiap indikator:
  - Kontras rendah  -> CLAHE MEMBANTU  -> memicu enhancement.
  - Blur            -> CLAHE tidak memulihkan detail, tetapi ambang ini sudah
                       dipakai sejak awal sebagai pemicu; dipertahankan agar
                       perilaku sistem tidak berubah.
  - Noise tinggi    -> CLAHE justru MEMPERKUAT noise, jadi noise TIDAK memicu
                       CLAHE. Noise hanya memunculkan PERINGATAN bahwa citra
                       perlu ditinjau ulang. Karena itu is_low_quality()
                       (pemicu CLAHE) sengaja tidak memakai noise.
"""
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# AMBANG OPERASIONAL GATE
#
# AMBANG KONTRAS 72,2: ditetapkan pada 1.318 pasien VALIDASI dan dikunci di
# results/patient_eval/KUNCI.json, supaya semua mode memakai gate yang sama
# dengan evaluasi per pasien. Keuntungan Model B di bawah 72,2 TIDAK signifikan
# (+0,0035 AUC; IK 95% -0,0019 s.d. +0,0087). Nilai lama 68,8 berasal dari
# src/gate_operating_point.py (6.000 citra uji lama).
#
# Ketajaman dari persentil ke-10 604 citra CT klinis. Citra di bawah ambang ini
# IKUT diarahkan ke CLAHE + Model B (seperti pada evaluasi), dan juga diberi
# peringatan karena CLAHE tidak memulihkan detail yang hilang akibat blur.
# ---------------------------------------------------------------------------
BLUR_THRESHOLD = 255.0      # var of Laplacian; di bawah ini = buram
CONTRAST_THRESHOLD = 72.2   # std dev; di bawah ini = kontras rendah

# ---------------------------------------------------------------------------
# KRITERIA CITRA REFERENSI (khusus eksperimen, BUKAN ambang operasional)
#
# Eksperimen Stage 1 dan Stage 2 memerlukan citra "berkualitas baik" sebagai
# ground truth sebelum didegradasi secara terkontrol. Syaratnya sengaja
# dibuat LEBIH KETAT daripada ambang gate: citra acuan harus benar-benar
# baik, sedangkan ambang gate hanya menentukan kapan CLAHE menguntungkan.
# Memakai satu angka untuk dua keperluan berbeda akan membuat citra
# berkontras sedang ikut dianggap ground truth.
# ---------------------------------------------------------------------------
REFERENCE_CONTRAST_MIN = 81.0
REFERENCE_BLUR_MIN = 255.0

# Ambang noise terkalibrasi pada 300 citra CT klinis RS lokal - populasi yang
# SAMA dengan kalibrasi blur & kontras (src/calibrate_noise.py).
NOISE_THRESHOLD = 1.8532

#: kernel Immerkaer (1996) - dipertahankan untuk pembandingan, BUKAN produksi
_NOISE_KERNEL = np.array([[1, -2, 1],
                          [-2, 4, -2],
                          [1, -2, 1]], dtype=np.float64)


def estimate_noise_sigma_immerkaer(image):
    """
    Estimasi sigma noise ala Immerkaer (1996).

    TIDAK dipakai di jalur produksi: rata-rata respons kernel ikut membesar
    oleh detail anatomi, sehingga citra tajam salah dinilai ber-noise.
    Disediakan hanya untuk pembandingan pada src/calibrate_noise.py.
    """
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = image.shape
    if h < 3 or w < 3:
        return 0.0
    conv = cv2.filter2D(image.astype(np.float64), -1, _NOISE_KERNEL)
    return float(np.sqrt(np.pi / 2) * np.abs(conv).sum() / (6.0 * (w - 2) * (h - 2)))


def estimate_noise_sigma(image):
    """
    Estimasi sigma noise robust (Donoho & Johnstone, 1994) - DIPAKAI PRODUKSI.

    Subband diagonal Haar satu tingkat: HH = (a - b - c + d)/2, lalu
    sigma = median(|HH|)/0,6745. Median membuat tepi dan detail tajam tidak
    mendominasi estimasi, sehingga citra tajam tidak salah dinilai ber-noise.
    """
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    x = image.astype(np.float64)
    h, w = x.shape
    if h < 2 or w < 2:
        return 0.0
    x = x[:h - (h % 2), :w - (w % 2)]
    a, b = x[0::2, 0::2], x[0::2, 1::2]
    c, d = x[1::2, 0::2], x[1::2, 1::2]
    hh = (a - b - c + d) / 2.0
    return float(np.median(np.abs(hh)) / 0.6745)


def quality_metrics(image):
    """Hitung skor blur, kontras, & noise untuk citra grayscale."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.Laplacian(image, cv2.CV_64F).var()
    contrast = float(image.std())
    noise = estimate_noise_sigma(image)
    return {"blur": float(blur), "contrast": contrast, "noise": noise}


def is_low_quality(image, blur_thresh=BLUR_THRESHOLD, contrast_thresh=CONTRAST_THRESHOLD):
    """
    True jika citra perlu enhancement CLAHE (blur ATAU kontras di bawah ambang).

    SENGAJA TIDAK memakai noise: CLAHE memperkuat noise, sehingga citra
    ber-noise tinggi tidak boleh otomatis di-enhance. Noise ditangani sebagai
    peringatan di assess().
    """
    m = quality_metrics(image)
    return m["blur"] < blur_thresh or m["contrast"] < contrast_thresh


def assess(image):
    """
    Penilaian lengkap untuk dipakai backend/website.

    Return dict: metrik + verdict + alasan + peringatan.
      recommend_clahe : True hanya bila kontras/ketajaman di bawah ambang.
      high_noise      : True bila sigma noise melebihi ambang -> PERINGATAN,
                        bukan pemicu CLAHE.
    """
    m = quality_metrics(image)
    low_blur = m["blur"] < BLUR_THRESHOLD
    low_contrast = m["contrast"] < CONTRAST_THRESHOLD
    high_noise = m["noise"] > NOISE_THRESHOLD
    low = low_blur or low_contrast

    reasons, warnings = [], []
    if low_blur:
        reasons.append("ketajaman rendah (buram)")
        warnings.append("Citra tampak buram; CLAHE tidak memulihkan detail yang "
                        "hilang akibat blur. Pertimbangkan pengambilan ulang.")
    if low_contrast:
        reasons.append("kontras rendah (pucat/foggy)")
    if high_noise:
        reasons.append("noise berlebih")
        warnings.append("Tingkat noise tinggi; peningkatan kontras dapat "
                        "memperkuat derau. Hasil perlu ditinjau lebih lanjut.")

    return {
        "blur": round(m["blur"], 1),
        "contrast": round(m["contrast"], 1),
        "noise": round(m["noise"], 3),
        "blur_threshold": BLUR_THRESHOLD,
        "contrast_threshold": CONTRAST_THRESHOLD,
        "noise_threshold": NOISE_THRESHOLD,
        "low_quality": low or high_noise,
        "recommend_clahe": low,
        "high_noise": high_noise,
        "warnings": warnings,
        "reason": ", ".join(reasons) if reasons else "kualitas memadai",
    }


# ---------- Self-test ----------
if __name__ == "__main__":
    print("Quality gate self-test (threshold terkalibrasi)...\n")
    print(f"  BLUR_THRESHOLD     = {BLUR_THRESHOLD} (var of Laplacian, p10)")
    print(f"  CONTRAST_THRESHOLD = {CONTRAST_THRESHOLD} (std dev, p10)")
    print(f"  NOISE_THRESHOLD    = {NOISE_THRESHOLD} (sigma MAD-wavelet, "
          f"titik tengah celah)\n")

    sharp = np.zeros((224, 224), dtype=np.uint8)
    cv2.rectangle(sharp, (50, 50), (174, 174), 255, -1)
    cv2.circle(sharp, (112, 112), 30, 0, -1)
    print(f"SHARP  -> {assess(sharp)}\n")

    blurry = cv2.GaussianBlur(sharp, (31, 31), 10)
    print(f"BLURRY -> {assess(blurry)}\n")

    rng = np.random.default_rng(0)
    noisy = np.clip(sharp.astype(np.int16)
                    + rng.normal(0, 25, sharp.shape), 0, 255).astype(np.uint8)
    print(f"NOISY  -> {assess(noisy)}")