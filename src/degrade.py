"""
degrade.py - Degradasi terkontrol + metrik kualitas citra untuk evaluasi Stage 1.

Dipakai bersama oleh:
  - clahe_param_sweep.py  (Tabel: variasi 12 kombinasi clip x tile)
  - clahe_final_eval.py   (Tabel: perbandingan metode & per jenis degradasi)
  - clahe_stats.py        (Tabel: uji normalitas & uji beda)

KENAPA DEGRADASI TERKONTROL?
  MSE/PSNR/SSIM butuh citra ACUAN (reference). Kalau CLAHE diukur langsung
  terhadap citra aslinya, metrik tsb hanya mengukur "seberapa banyak citra
  berubah" - makin agresif CLAHE makin jelek skornya. Itu terbalik.
  Dengan degradasi terkontrol kita punya:
      A = citra referensi berkualitas baik      (ground truth)
      B = A yang didegradasi                    (kontrol negatif)
      C = CLAHE(B)                              (perlakuan)
  lalu MSE/PSNR/SSIM dihitung terhadap A. Sekarang metriknya punya optimum
  interior: CLAHE yang mengembalikan B mendekati A akan menang.

JENIS DEGRADASI (sesuai Bab 3 laporan):
  contrast   - penurunan kontras (citra redup/foggy)   <- fokus utama CLAHE
  noise      - Gaussian noise
  blur       - Gaussian blur
  motion     - motion blur (simulasi gerakan pasien)
  combined   - gabungan kontras + noise + blur ringan

TINGKAT: ringan / sedang / berat

METRIK:
  mse, psnr, ssim   : terhadap citra referensi (skimage)
  entropy           : Shannon entropy (bit)
  cii               : Contrast Improvement Index (Beghdadi & Le Negrate, 1989)
                      rasio kontras lokal rata-rata terhadap citra pembanding
  sharpness         : variance of Laplacian (Pech-Pacheco et al., 2000)
  contrast          : standar deviasi intensitas (Gonzalez & Woods)
"""

import cv2
import numpy as np
from skimage.metrics import mean_squared_error as sk_mse
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim

# ---------------------------------------------------------------- degradasi

#: parameter tiap (jenis, tingkat). Nilai kontras 0,8/0,6/0,4 mengikuti Tabel 3
#: laporan (faktor kontras 0,4; 0,6; 0,8).
DEGRADATION_LEVELS = {
    "contrast": {"ringan": 0.8, "sedang": 0.6, "berat": 0.4},
    "contrast_local": {"ringan": 0, "sedang": 1, "berat": 2},  # indeks preset
    "noise":    {"ringan": 5.0, "sedang": 10.0, "berat": 15.0},
    "blur":     {"ringan": 1.0, "sedang": 1.8, "berat": 2.6},
    "motion":   {"ringan": 5, "sedang": 9, "berat": 13},
    "combined": {"ringan": 0, "sedang": 1, "berat": 2},   # indeks preset di bawah
}

#: preset kontras LOKAL: (alpha_min, alpha_max, amplitudo kabut aditif)
#: alpha bervariasi mulus di seluruh bidang citra sehingga penurunan kontras
#: TIDAK seragam - inilah yang membedakannya dari `contrast`.
LOCAL_CONTRAST_PRESETS = [
    (0.70, 0.90, 6.0),    # ringan
    (0.50, 0.75, 14.0),   # sedang
    (0.30, 0.60, 22.0),   # berat
]

#: preset degradasi gabungan: (faktor kontras, sigma noise, sigma blur)
COMBINED_PRESETS = [
    (0.8, 4.0, 0.8),   # ringan
    (0.6, 8.0, 1.2),   # sedang
    (0.4, 12.0, 1.8),  # berat
]

DEGRADATION_TYPES = list(DEGRADATION_LEVELS.keys())
DEGRADATION_GRADES = ["ringan", "sedang", "berat"]

#: label Indonesia untuk tabel laporan
TYPE_LABEL_ID = {
    "contrast": "Penurunan kontras global",
    "contrast_local": "Penurunan kontras lokal (foggy)",
    "noise": "Gaussian noise",
    "blur": "Gaussian blur",
    "motion": "Motion blur",
    "combined": "Degradasi gabungan",
}


def _reduce_contrast(img, factor):
    """Turunkan kontras terhadap mean citra -> citra tampak redup/foggy."""
    m = float(img.mean())
    out = (img.astype(np.float32) - m) * float(factor) + m
    return np.clip(out, 0, 255).astype(np.uint8)


def _smooth_field(shape, lo, hi, rng, coarse=4):
    """Medan acak halus (low-frequency) bernilai di [lo, hi], seukuran citra."""
    small = rng.random((coarse, coarse)).astype(np.float32)
    field = cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    field = cv2.GaussianBlur(field, (0, 0), sigmaX=max(shape) / 8.0)
    mn, mx = float(field.min()), float(field.max())
    field = (field - mn) / (mx - mn + 1e-9)
    return lo + field * (hi - lo)


def _reduce_contrast_local(img, preset_idx, rng):
    """
    Penurunan kontras LOKAL: faktor kontras bervariasi mulus di seluruh bidang
    citra, ditambah kabut aditif yang juga bervariasi.

    Kenapa dibedakan dari `contrast`: penurunan kontras GLOBAL adalah
    transformasi affine tunggal, sehingga Histogram Equalization global dapat
    membalikkannya hampir sempurna - itu membuat pembandingan HE vs CLAHE
    menjadi menyesatkan. Degradasi lokal ini lebih menyerupai citra CT yang
    tampak foggy pada praktik nyata (scatter, beam hardening, artefak sebagian
    bidang) dan tidak dapat dibalik oleh satu pemetaan intensitas global.
    """
    a_lo, a_hi, haze_amp = LOCAL_CONTRAST_PRESETS[int(preset_idx)]
    alpha = _smooth_field(img.shape, a_lo, a_hi, rng, coarse=4)
    haze = _smooth_field(img.shape, 0.0, haze_amp, rng, coarse=3)
    m = float(img.mean())
    out = (img.astype(np.float32) - m) * alpha + m + haze
    return np.clip(out, 0, 255).astype(np.uint8)


def _add_gaussian_noise(img, sigma, rng):
    out = img.astype(np.float32) + rng.normal(0.0, float(sigma), img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _gaussian_blur(img, sigma):
    k = int(2 * round(3 * float(sigma)) + 1)   # kernel ~ 6 sigma, selalu ganjil
    k = max(3, k)
    return cv2.GaussianBlur(img, (k, k), float(sigma))


def _motion_blur(img, length, angle_deg=0.0):
    """Motion blur linear: kernel garis sepanjang `length` piksel."""
    length = int(length)
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, M, (length, length))
    s = kernel.sum()
    if s > 0:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


def degrade(img, dtype, grade, seed=42):
    """
    Terapkan degradasi terkontrol pada citra grayscale uint8.

    Args:
        img   : np.ndarray uint8 (H, W)
        dtype : salah satu DEGRADATION_TYPES
        grade : 'ringan' | 'sedang' | 'berat'
        seed  : seed RNG supaya noise reproducible per citra

    Returns:
        np.ndarray uint8 hasil degradasi
    """
    if dtype not in DEGRADATION_LEVELS:
        raise ValueError(f"Jenis degradasi tidak dikenal: {dtype}")
    if grade not in DEGRADATION_GRADES:
        raise ValueError(f"Tingkat degradasi tidak dikenal: {grade}")

    rng = np.random.default_rng(seed)
    p = DEGRADATION_LEVELS[dtype][grade]

    if dtype == "contrast":
        return _reduce_contrast(img, p)
    if dtype == "contrast_local":
        return _reduce_contrast_local(img, p, rng)
    if dtype == "noise":
        return _add_gaussian_noise(img, p, rng)
    if dtype == "blur":
        return _gaussian_blur(img, p)
    if dtype == "motion":
        return _motion_blur(img, p, angle_deg=float(rng.uniform(0, 180)))
    if dtype == "combined":
        cf, ns, bs = COMBINED_PRESETS[int(p)]
        out = _reduce_contrast(img, cf)
        out = _gaussian_blur(out, bs)
        out = _add_gaussian_noise(out, ns, rng)
        return out
    raise AssertionError("unreachable")


# ------------------------------------------------------------- enhancement

def apply_clahe(img, clip, tile):
    """CLAHE dengan clipLimit & tileGridSize tertentu (citra grayscale uint8)."""
    c = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile)))
    return c.apply(img)


def apply_he(img):
    """Histogram Equalization global - pembanding klasik untuk CLAHE."""
    return cv2.equalizeHist(img)


# ----------------------------------------------------------------- metrik

def shannon_entropy(img):
    """Shannon entropy (bit) citra 8-bit."""
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def sharpness(img):
    """Ketajaman: variance of Laplacian (Pech-Pacheco et al., 2000)."""
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def contrast_std(img):
    """Kontras global: standar deviasi intensitas (Gonzalez & Woods)."""
    return float(img.std())


def local_contrast(img, ksize=3):
    """
    Kontras lokal rata-rata ala Michelson pada jendela ksize x ksize:
        C = mean( (max - min) / (max + min) )
    Dipakai sebagai basis Contrast Improvement Index (CII).
    """
    k = np.ones((ksize, ksize), np.uint8)
    mx = cv2.dilate(img, k).astype(np.float64)
    mn = cv2.erode(img, k).astype(np.float64)
    denom = mx + mn
    c = np.divide(mx - mn, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(c.mean())


def cii(img_enhanced, img_reference_for_ratio):
    """
    Contrast Improvement Index = kontras_lokal(hasil) / kontras_lokal(pembanding).

    CII > 1 berarti kontras lokal meningkat terhadap citra pembanding.
    Pembanding yang dipakai di laporan ini adalah citra TERDEGRADASI
    (yaitu: seberapa besar CLAHE memperbaiki citra yang rusak).
    """
    base = local_contrast(img_reference_for_ratio)
    if base <= 1e-12:
        return float("nan")
    return float(local_contrast(img_enhanced) / base)


def full_metrics(img, reference, degraded=None):
    """
    Hitung seluruh metrik satu citra.

    Args:
        img       : citra yang dinilai (uint8)
        reference : citra referensi berkualitas baik (uint8) -> untuk MSE/PSNR/SSIM
        degraded  : citra terdegradasi (uint8) -> pembanding CII.
                    Kalau None, CII dihitung terhadap `reference`.

    Returns: dict metrik
    """
    base_for_cii = degraded if degraded is not None else reference
    identical = np.array_equal(img, reference)
    return {
        "mse": 0.0 if identical else float(sk_mse(reference, img)),
        "psnr": float("inf") if identical else float(sk_psnr(reference, img, data_range=255)),
        "ssim": 1.0 if identical else float(sk_ssim(reference, img, data_range=255)),
        "entropy": shannon_entropy(img),
        "cii": cii(img, base_for_cii),
        "sharpness": sharpness(img),
        "contrast": contrast_std(img),
    }


METRIC_KEYS = ["mse", "psnr", "ssim", "entropy", "cii", "sharpness"]

#: label Indonesia untuk baris tabel laporan
METRIC_LABEL_ID = {
    "mse": "MSE",
    "psnr": "PSNR",
    "ssim": "SSIM",
    "entropy": "Entropy",
    "cii": "CII",
    "sharpness": "Ketajaman",
    "contrast": "Kontras",
}


# ---------------------------------------------------------------- self-test

if __name__ == "__main__":
    print("Self-test degrade.py\n" + "=" * 60)
    rng = np.random.default_rng(0)
    ref = np.zeros((256, 256), np.uint8)
    cv2.circle(ref, (128, 128), 110, 210, -1)
    cv2.circle(ref, (128, 128), 100, 85, -1)
    cv2.circle(ref, (160, 110), 20, 165, -1)
    ref = np.clip(ref.astype(np.int16) + rng.integers(-12, 12, ref.shape), 0, 255).astype(np.uint8)

    print(f"{'jenis':<10}{'tingkat':<9}{'PSNR deg':>9}{'PSNR CLAHE':>12}"
          f"{'SSIM deg':>10}{'SSIM CLAHE':>12}{'CII':>7}")
    print("-" * 60)
    for t in DEGRADATION_TYPES:
        for g in DEGRADATION_GRADES:
            deg = degrade(ref, t, g)
            enh = apply_clahe(deg, 2.0, 8)
            md = full_metrics(deg, ref, deg)
            me = full_metrics(enh, ref, deg)
            print(f"{t:<10}{g:<9}{md['psnr']:>9.2f}{me['psnr']:>12.2f}"
                  f"{md['ssim']:>10.3f}{me['ssim']:>12.3f}{me['cii']:>7.2f}")
    print("-" * 60)
    print("[OK] degrade.py berjalan.")
