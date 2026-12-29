"""
Synapse backend - sistem DUA TAHAP ADAPTIF: Quality Gate me-ROUTING model.
  - Citra TIDAK di-CLAHE  -> Model A (dilatih tanpa CLAHE) pada citra asli
  - Citra di-CLAHE        -> Model B (dilatih dengan CLAHE) pada citra ter-CLAHE
Tiap model selalu menerima input yang cocok dengan kondisi training-nya
(tidak ada train/inference mismatch di jalur mana pun).

Model: MobileNetV4-hybrid-large (384).
  Model A: test AUC 0.9656 (no-CLAHE).
  Model B: val  AUC 0.9551 (CLAHE-all), dikalibrasi Platt (skor mentah terkompres).

Alur:
  1. POST /assess        -> quality gate menilai citra (low/oke + alasan)
  2. POST /detect        -> ROUTING: apply_clahe=false->Model A | true->CLAHE+Model B
  3. POST /detect_batch  -> bulk sampai 50 citra (satu mode untuk seluruh batch)
  4. POST /detect_gradcam-> 1 citra + Grad-CAM overlay (model sesuai routing)
  5. POST /clahe         -> versi citra ter-enhance (untuk ditampilkan) + skor kontras
  6. POST /detect_patient-> satu seri CT satu pasien, konfigurasi terkunci (>= 3 irisan positif)
"""
import io
import json
import math
import base64
import hashlib
from typing import List

import numpy as np
import cv2
import torch
import timm
from PIL import Image
import torchvision.transforms as T
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

# ============================================================
# SETUP MODEL
# ============================================================
BACKBONE = "mobilenetv4_hybrid_large.ix_e600_r384_in1k"
MODEL_A_PATH = "synapse_model.pt"      # Model A: dilatih TANPA CLAHE
MODEL_B_PATH = "synapse_model_b.pt"    # Model B: dilatih DENGAN CLAHE
IMG_SIZE = 384
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_BATCH = 50

# AMBANG KONTRAS 72,2: ditetapkan pada 1.318 pasien VALIDASI dan dikunci di
# results/patient_eval/KUNCI.json, supaya semua mode memakai gate yang sama
# dengan evaluasi per pasien. Keuntungan Model B di bawah 72,2 TIDAK signifikan
# (+0,0035 AUC; IK 95% -0,0019 s.d. +0,0087).
CONTRAST_THRESHOLD = 72.2
# Ketajaman dari persentil ke-10 604 citra CT klinis. Citra di bawah ambang ini
# IKUT diarahkan ke CLAHE + Model B (seperti pada evaluasi), dan juga diberi
# peringatan karena CLAHE tidak memulihkan detail yang hilang akibat blur.
BLUR_THRESHOLD = 255.0
# Ambang noise dikalibrasi pada 300 citra CT klinis RS lokal, yaitu populasi
# yang SAMA dengan kalibrasi ambang blur & kontras di atas
# (src/calibrate_noise.py -> results/noise_calib/rs_local).
# Noise TIDAK memicu CLAHE - CLAHE justru memperkuat derau - melainkan hanya
# memunculkan peringatan agar hasil ditinjau ulang.
NOISE_THRESHOLD = 1.8532

# Validasi unggahan
MAX_UPLOAD_MB = 10
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
# CATATAN: DICOM sengaja TIDAK dicantumkan. Pillow tidak memiliki dekoder DICOM,
# sehingga berkas .dcm pasti gagal dibaca. Mencantumkannya di sini akan membuat
# sistem mengiklankan format yang selalu ditolaknya sendiri. Konversi DICOM ke
# PNG dilakukan di luar aplikasi web (lihat src/build_subset.py).
ALLOWED_FORMATS = {"PNG", "JPEG", "JPG", "BMP", "TIFF"}

# Operating thresholds + kalibrasi
THRESHOLD_A = 0.5        # Model A terkalibrasi baik -> ambang standar
# Model B: skor mentah terkompres -> Platt scaling (RSNA val, CLAHE-all)
#   prob_terkalibrasi = sigmoid(CAL_A * logit + CAL_B)
CAL_A = 0.464685
CAL_B = 1.825964
THRESHOLD_B = 0.3107     # ambang pada prob TERKALIBRASI Model B

# ============================================================
# MODE PER PASIEN - KONFIGURASI TERKUNCI (results/patient_eval/KUNCI.json)
# Inilah konfigurasi yang diuji pada 1.319 pasien RSNA. JANGAN diubah: angka
# kinerja di bawah hanya berlaku untuk nilai-nilai ini. Ambang irisan = THRESHOLD_A/B.
# ============================================================
PASIEN_GATE_KONTRAS = 72.2
PASIEN_GATE_KETAJAMAN = 255.0
PASIEN_MIN_POSITIF = 3
# Syarat seri utuh >= 20 irisan. Seri yang benar-benar diuji berisi 24-55 irisan;
# 20-23 dan 56-60 tetap diterima, tetapi diberi peringatan.
PASIEN_MIN_IRISAN = 20
PASIEN_MAKS_IRISAN = 60
PASIEN_MIN_TERUJI = 24
PASIEN_MAKS_TERUJI = 55
# results/patient_eval/test_laporan_akhir.json -> "Sistem"
PASIEN_KINERJA = {"pasien": 1319, "positif": 126, "sensitivitas": 88.9,
                  "spesifisitas": 79.3, "ppv": 31.2, "npv": 98.5}

print(f"Loading models on {DEVICE}...")
def _load(path):
    m = timm.create_model(BACKBONE, pretrained=False, num_classes=1, in_chans=3)
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    return m.to(DEVICE).eval()

model_a = _load(MODEL_A_PATH)
model_b = _load(MODEL_B_PATH)
print("Both models loaded (A=no-CLAHE, B=CLAHE).")

preprocess = T.Compose([
    T.Grayscale(num_output_channels=3),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
])
to_display = T.Compose([
    T.Grayscale(num_output_channels=3),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
])

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


# ============================================================
# QUALITY GATE
# ============================================================
def estimate_noise_sigma(gray):
    """
    Estimasi sigma noise robust (Donoho & Johnstone, 1994).

    Subband diagonal Haar satu tingkat: HH = (a - b - c + d)/2, lalu
    sigma = median(|HH|)/0,6745. MEDIAN dipakai (bukan rata-rata) supaya tepi
    dan detail anatomi yang tajam tidak salah dihitung sebagai derau.
    Harus identik dengan src/quality_gate.py:estimate_noise_sigma.
    """
    x = gray.astype(np.float64)
    h, w = x.shape
    if h < 2 or w < 2:
        return 0.0
    x = x[:h - (h % 2), :w - (w % 2)]
    a, b = x[0::2, 0::2], x[0::2, 1::2]
    c, d = x[1::2, 0::2], x[1::2, 1::2]
    hh = (a - b - c + d) / 2.0
    return float(np.median(np.abs(hh)) / 0.6745)


def ke_384(pil):
    """uint8 abu-abu 384x384 (INTER_AREA). Dipakai SEMUA mode sebelum gate, supaya citra yang
    sama mendapat nilai mutu dan jalur yang sama, berapa pun ukuran aslinya."""
    g = np.array(pil.convert("L"))
    if g.shape != (IMG_SIZE, IMG_SIZE):
        g = cv2.resize(g, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return g


def citra_model(pil):
    """Citra 384x384 yang dinilai model. CLAHE diterapkan SETELAH ini, sama dengan data latih,
    evaluasi, dan mode Per Pasien."""
    return Image.fromarray(ke_384(pil))


def _png_b64(gray):
    _, buf = cv2.imencode(".png", gray)
    return "data:image/png;base64," + base64.b64encode(buf).decode("utf-8")


def quality_assess(pil):
    gray = ke_384(pil)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())
    noise = estimate_noise_sigma(gray)

    low_blur = blur < BLUR_THRESHOLD
    low_contrast = contrast < CONTRAST_THRESHOLD
    high_noise = noise > NOISE_THRESHOLD
    low = low_blur or low_contrast

    reasons, warnings = [], []
    if low_blur:
        reasons.append("ketajaman rendah (buram)")
        warnings.append("Citra tampak buram. CLAHE tidak memulihkan detail yang "
                        "hilang akibat blur; pertimbangkan pengambilan ulang.")
    if low_contrast:
        reasons.append("kontras rendah (pucat)")
    if high_noise:
        reasons.append("noise berlebih")
        warnings.append("Tingkat noise tinggi. Peningkatan kontras dapat "
                        "memperkuat derau, sehingga hasil perlu ditinjau ulang.")

    return {
        "blur": round(blur, 1),
        "contrast": round(contrast, 1),
        "noise": round(noise, 3),
        "blur_threshold": BLUR_THRESHOLD,
        "contrast_threshold": CONTRAST_THRESHOLD,
        "noise_threshold": NOISE_THRESHOLD,
        # low_quality menandai "perlu perhatian" (termasuk noise),
        # recommend_clahe menandai "CLAHE akan membantu" (TANPA noise).
        "low_quality": low or high_noise,
        "recommend_clahe": low,
        "high_noise": high_noise,
        "warnings": warnings,
        "reason": ", ".join(reasons) if reasons else "kualitas memadai",
    }


# ============================================================
# VALIDASI UNGGAHAN
# ============================================================
def _error(pesan, kode=400, **extra):
    """Respons penolakan yang rapi (bukan HTTP 500) agar bisa ditampilkan UI."""
    return JSONResponse(status_code=kode, content={"error": pesan, **extra})


async def read_image(upload):
    """
    Baca satu unggahan dan validasi ukuran, format, serta keterbacaannya.

    Return (pil, None) kalau valid, atau (None, JSONResponse) kalau ditolak.
    """
    contents = await upload.read()
    nama = upload.filename or "berkas"

    if not contents:
        return None, _error(f"Berkas '{nama}' kosong.", nama_berkas=nama)

    size_mb = len(contents) / 1024 / 1024
    if len(contents) > MAX_UPLOAD_BYTES:
        return None, _error(
            f"Ukuran berkas {size_mb:.1f} MB melebihi batas maksimum "
            f"{MAX_UPLOAD_MB} MB.", kode=413,
            nama_berkas=nama, ukuran_mb=round(size_mb, 2),
            batas_mb=MAX_UPLOAD_MB)

    try:
        pil = Image.open(io.BytesIO(contents))
        fmt = (pil.format or "").upper()
        pil.load()               # paksa dekode penuh -> berkas rusak ketahuan
    except Exception:
        return None, _error(
            f"Berkas '{nama}' tidak dapat dibaca sebagai citra. Pastikan berkas "
            f"tidak rusak dan berformat "
            f"{', '.join(sorted(ALLOWED_FORMATS))}.", nama_berkas=nama)

    if fmt and fmt not in ALLOWED_FORMATS:
        return None, _error(
            f"Format '{fmt}' tidak didukung. Gunakan "
            f"{', '.join(sorted(ALLOWED_FORMATS))}.",
            nama_berkas=nama, format_terdeteksi=fmt)

    return pil, None


def apply_clahe_pil(pil):
    gray = np.array(pil.convert("L"))
    enhanced = _clahe.apply(gray)
    return Image.fromarray(enhanced)


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


# ============================================================
# INFERENCE + ROUTING
# ============================================================
@torch.no_grad()
def _logit_one(model, pil):
    x = preprocess(pil).unsqueeze(0).to(DEVICE)
    return float(model(x)[0, 0].item())


@torch.no_grad()
def _logits_batch(model, pils):
    xs = torch.stack([preprocess(p) for p in pils]).to(DEVICE)
    return model(xs).cpu().numpy().ravel()


def _prob_from_logit(logit, use_clahe):
    """Model A: sigmoid(logit). Model B: Platt-calibrated."""
    if use_clahe:
        return _sigmoid(CAL_A * logit + CAL_B)
    return _sigmoid(logit)


def _result(prob, thr):
    """Hasil + confidence relatif-threshold (50% di ambang, 100% di ekstrem).
    Untuk thr=0.5 ini identik dengan prob*100 (tampilan Model A tak berubah)."""
    has = prob >= thr
    if has:
        conf = 50.0 + 50.0 * (prob - thr) / (1.0 - thr + 1e-9)
    else:
        conf = 50.0 + 50.0 * (thr - prob) / (thr + 1e-9)
    return {
        "hasICH": bool(has),
        "confidence": round(conf, 1),
        "probability": round(prob, 4),
    }


def route_predict_one(pil, use_clahe):
    """Routing 1 citra: pilih model + input + kalibrasi + threshold sesuai jalur."""
    if use_clahe:
        pil_in = apply_clahe_pil(pil)
        logit = _logit_one(model_b, pil_in)
        prob = _prob_from_logit(logit, True)
        out = _result(prob, THRESHOLD_B)
        out["model"] = "B (CLAHE)"
    else:
        logit = _logit_one(model_a, pil)
        prob = _prob_from_logit(logit, False)
        out = _result(prob, THRESHOLD_A)
        out["model"] = "A (tanpa CLAHE)"
    out["clahe_applied"] = use_clahe
    return out


# ============================================================
# MODE PER PASIEN
# ============================================================
def siapkan_irisan(pil):
    """Samakan dengan evaluasi: uint8 abu-abu, 384x384 (INTER_AREA) SEBELUM gate."""
    if pil.mode.startswith(("I", "F")):
        raise ValueError("Citra 16-bit belum di-windowing. Ekspor sebagai PNG/JPG "
                         "8-bit dengan jendela otak (WL 40, WW 80).")
    return ke_384(pil)


@torch.no_grad()
def prediksi_pasien(irisan):
    """Gate per irisan -> Model A, atau CLAHE + Model B. Return satu dict per irisan."""
    info = []
    for g in irisan:
        kontras, tajam = float(g.std()), float(cv2.Laplacian(g, cv2.CV_64F).var())
        info.append((kontras, tajam, kontras < PASIEN_GATE_KONTRAS or tajam < PASIEN_GATE_KETAJAMAN))
    logit = np.zeros(len(irisan))
    # CLAHE dibuat per permintaan: objek cv2 tidak aman dipakai bersama antar-thread
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    mean = torch.tensor(MEAN).view(1, 3, 1, 1).to(DEVICE)
    std = torch.tensor(STD).view(1, 3, 1, 1).to(DEVICE)
    for jalur_b, model in ((False, model_a), (True, model_b)):
        idx = [i for i, q in enumerate(info) if q[2] == jalur_b]
        for k in range(0, len(idx), 32):
            bagian = idx[k:k + 32]
            x = np.stack([clahe.apply(irisan[i]) if jalur_b else irisan[i] for i in bagian])
            x = torch.from_numpy(x).to(DEVICE).float().div(255)[:, None].expand(-1, 3, -1, -1)
            logit[bagian] = model((x - mean) / std).float().cpu().numpy().ravel()
    hasil = []
    for lg, (kontras, tajam, jalur_b) in zip(logit, info):
        prob = _prob_from_logit(float(lg), jalur_b)
        hasil.append({"hasICH": bool(prob >= (THRESHOLD_B if jalur_b else THRESHOLD_A)),
                      "probability": round(prob, 4), "model": "B" if jalur_b else "A",
                      "clahe_applied": bool(jalur_b), "blurry": tajam < PASIEN_GATE_KETAJAMAN,
                      "contrast": round(kontras, 1), "blur": round(tajam, 1)})
    return hasil


# ---- Grad-CAM ----
def _find_gradcam_target(m):
    dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
    cand, hooks = [], []
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Conv2d):
            def mk(nm):
                def hook(mo, i, o):
                    if isinstance(o, torch.Tensor) and o.dim() == 4 and 8 <= o.shape[2] <= 24:
                        cand.append(nm)
                return hook
            hooks.append(mod.register_forward_hook(mk(name)))
    with torch.no_grad():
        m(dummy)
    for h in hooks:
        h.remove()
    return cand[-1] if cand else None


_target_a = dict(model_a.named_modules()).get(_find_gradcam_target(model_a))
_target_b = dict(model_b.named_modules()).get(_find_gradcam_target(model_b))
print("Grad-CAM target layers resolved for both models.")


def compute_gradcam(x, model, target_layer):
    if target_layer is None:
        return None, None
    acts, grads = {}, {}
    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.__setitem__('v', o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__('v', go[0].detach()))
    logit = model(x)
    logit_val = float(logit[0, 0].item())
    model.zero_grad()
    logit[0, 0].backward()
    a = acts['v'][0].detach()
    g = grads['v'][0]
    w = g.mean(dim=(1, 2))
    cam = torch.relu((w[:, None, None] * a).sum(0)).cpu().numpy()
    h1.remove(); h2.remove()
    cam = np.maximum(cam, 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cam ** 1.5
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    cam = cv2.GaussianBlur(cam, (0, 0), sigmaX=4)
    return cam, logit_val


# ============================================================
# PERKIRAAN REGION ANATOMI FOKUS GRAD-CAM
# (tindak lanjut masukan ahli komputasi & ahli medis)
#
# BATASAN YANG HARUS DISAMPAIKAN APA ADANYA:
# ini BUKAN registrasi atlas otak dan BUKAN segmentasi. Region diperkirakan
# dari POSISI RELATIF titik berat panas Grad-CAM terhadap kotak batas kepala
# pada irisan aksial. Penamaannya membantu pembacaan klinis, tetapi tidak
# boleh dipakai sebagai penentu lokasi lesi.
#
# Konvensi radiologi: pada tampilan aksial standar, sisi KIRI citra adalah
# sisi KANAN pasien. Penamaan di bawah sudah memperhitungkan pencerminan ini.
# ============================================================
def _kotak_kepala(gray, ambang=25):
    """Kotak batas kepala = komponen terbesar dari area berintensitas > ambang."""
    isi = (gray > ambang).astype(np.uint8)
    isi = cv2.morphologyEx(isi, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(isi, connectivity=8)
    if n <= 1:
        h, w = gray.shape
        return 0, 0, w, h
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_TOP],
                  stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT])
    return int(x), int(y), max(int(w), 1), max(int(h), 1)


def perkirakan_region(pil, cam):
    """
    Perkirakan region anatomi yang menjadi fokus Grad-CAM.

    Return dict berisi label region, sisi pasien, posisi anteroposterior,
    koordinat titik berat (persen), dan proporsi panas yang jatuh di dalam
    kepala (indikator keandalan).
    """
    gray = np.array(pil.convert("L"))
    if gray.shape != cam.shape:
        gray = cv2.resize(gray, (cam.shape[1], cam.shape[0]),
                          interpolation=cv2.INTER_AREA)

    x0, y0, w, h = _kotak_kepala(gray)
    kepala = np.zeros_like(gray, dtype=bool)
    kepala[y0:y0 + h, x0:x0 + w] = True
    kepala &= (gray > 25)

    panas = np.maximum(cam, 0.0)
    total = float(panas.sum()) + 1e-9
    frac_dalam = float(panas[kepala].sum() / total)

    # titik berat panas, dibatasi ke area kepala
    p = np.where(kepala, panas, 0.0)
    if p.sum() <= 1e-9:
        p = panas
    ys, xs = np.nonzero(p > 0)
    if len(xs) == 0:
        return {"tersedia": False,
                "catatan": "Fokus Grad-CAM tidak dapat dilokalisasi."}
    bobot = p[ys, xs]
    cx = float((xs * bobot).sum() / bobot.sum())
    cy = float((ys * bobot).sum() / bobot.sum())

    fx = (cx - x0) / w          # 0 = tepi kiri citra, 1 = tepi kanan citra
    fy = (cy - y0) / h          # 0 = anterior (depan), 1 = posterior (belakang)

    # sisi pasien (perhatikan pencerminan radiologis)
    if fx < 0.40:
        sisi, sisi_citra = "hemisfer kanan", "kiri citra"
    elif fx > 0.60:
        sisi, sisi_citra = "hemisfer kiri", "kanan citra"
    else:
        sisi, sisi_citra = "garis tengah", "tengah citra"

    # posisi anteroposterior
    if fy < 0.33:
        lobus = "regio frontal (anterior)"
    elif fy > 0.67:
        lobus = "regio oksipital (posterior)"
    else:
        lobus = "regio parietotemporal (tengah)"

    # area sentral: dekat pusat pada kedua sumbu
    sentral = (0.40 <= fx <= 0.60) and (0.38 <= fy <= 0.68)
    if sentral:
        label = "Struktur sentral (sekitar ganglia basalis / sistem ventrikel)"
    elif sisi == "garis tengah":
        label = f"Sekitar garis tengah, {lobus}"
    else:
        label = f"{sisi.capitalize()} pasien, {lobus}"

    if frac_dalam < 0.5:
        keandalan = ("rendah - sebagian besar panas jatuh di luar area kepala, "
                     "perkiraan region tidak dapat diandalkan")
        # Jangan tampilkan nama region seolah pasti bila panasnya di luar kepala.
        label = ("Fokus model berada sebagian besar di LUAR area kepala "
                 "(kemungkinan artefak atau tepi citra) - region anatomi "
                 "tidak dapat diperkirakan")
    elif frac_dalam < 0.75:
        keandalan = "sedang - sebagian panas berada di luar area kepala"
    else:
        keandalan = "memadai - panas terpusat di dalam area kepala"

    return {
        "tersedia": True,
        "label": label,
        "sisi_pasien": sisi,
        "sisi_citra": sisi_citra,
        "posisi": lobus,
        "titik_berat_persen": {"x": round(100.0 * cx / gray.shape[1], 1),
                               "y": round(100.0 * cy / gray.shape[0], 1)},
        "panas_di_dalam_kepala_persen": round(100.0 * frac_dalam, 1),
        "keandalan": keandalan,
        "catatan": ("Perkiraan berdasarkan posisi relatif terhadap kotak batas "
                    "kepala pada irisan aksial, BUKAN registrasi atlas dan BUKAN "
                    "segmentasi lesi. Sisi pasien sudah memperhitungkan konvensi "
                    "radiologi (kiri citra = kanan pasien)."),
    }


def make_overlay_b64(pil, cam):
    disp = (to_display(pil).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    disp = cv2.cvtColor(disp, cv2.COLOR_RGB2BGR)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    mask = (cam[..., None] > 0.35)
    blended = cv2.addWeighted(disp, 0.55, heat, 0.45, 0)
    overlay = np.where(mask, blended, disp).astype(np.uint8)
    _, buf = cv2.imencode(".jpg", overlay)
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")


# ============================================================
# FASTAPI
# ============================================================
app = FastAPI(title="Synapse ICH Detection API (dual-model)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html><head><title>Synapse API</title>
    <style>body{font-family:sans-serif;background:#0B0F1C;color:#EAEEF7;
    text-align:center;padding:60px;}h1{color:#D97757;}.ok{color:#5FD6C8;}</style></head>
    <body><h1>Synapse ICH Detection API</h1>
    <p class="ok">Status: ONLINE - Two-Stage Adaptive (dual-model routing)</p>
    <p>Model A (no-CLAHE, AUC 0.9656) | Model B (CLAHE, terkalibrasi)</p>
    <p>Routing: /assess -> /detect (false=Model A | true=CLAHE+Model B)</p>
    <p>Endpoints: /assess, /detect, /detect_batch, /detect_patient, /detect_gradcam, /clahe</p>
    </body></html>
    """


@app.get("/health")
def health():
    return {"status": "ok", "backbone": BACKBONE, "device": DEVICE, "max_batch": MAX_BATCH,
            "models": {"A": "no-CLAHE", "B": "CLAHE (Platt-calibrated)"},
            "threshold_a": THRESHOLD_A, "threshold_b": THRESHOLD_B,
            "blur_threshold": BLUR_THRESHOLD, "contrast_threshold": CONTRAST_THRESHOLD,
            "noise_threshold": NOISE_THRESHOLD,
            "patient_mode": {"gate_contrast": PASIEN_GATE_KONTRAS, "gate_blur": PASIEN_GATE_KETAJAMAN,
                             "min_positive": PASIEN_MIN_POSITIF, "min_slices": PASIEN_MIN_IRISAN,
                             "max_slices": PASIEN_MAKS_IRISAN, "min_tested_slices": PASIEN_MIN_TERUJI,
                             "max_tested_slices": PASIEN_MAKS_TERUJI},
            "max_upload_mb": MAX_UPLOAD_MB,
            "allowed_formats": sorted(ALLOWED_FORMATS)}


@app.post("/assess")
async def assess_endpoint(image: UploadFile = File(...)):
    """TAHAP 1: Quality gate. Menilai apakah citra perlu CLAHE (-> menentukan model)."""
    pil, err = await read_image(image)
    if err:
        return err
    # image_384 = citra yang dinilai model, untuk ditampilkan di halaman
    return {**quality_assess(pil), "image_384": _png_b64(ke_384(pil))}


@app.post("/detect")
async def detect(image: UploadFile = File(...), apply_clahe: str = Form("false")):
    """TAHAP 2 (ROUTING): apply_clahe=false -> Model A (citra asli);
    true -> CLAHE -> Model B (terkalibrasi). Tiap model menerima input sesuai trainingnya."""
    pil, err = await read_image(image)
    if err:
        return err
    use_clahe = str(apply_clahe).lower() == "true"
    return route_predict_one(citra_model(pil), use_clahe)


@app.post("/detect_batch")
async def detect_batch(images: List[UploadFile] = File(...), apply_clahe: str = Form("auto")):
    """Bulk sampai 50 citra. apply_clahe=auto -> gate per citra (sama dengan /assess):
    di bawah ambang ke CLAHE + Model B, selebihnya Model A.
    false/true memaksa semua citra ke satu jalur (untuk skrip evaluasi)."""
    if len(images) > MAX_BATCH:
        return _error(f"Maksimal {MAX_BATCH} gambar per request. "
                      f"Diterima: {len(images)}.")
    paksa = {"true": True, "false": False}.get(str(apply_clahe).lower())
    pils, names, bad = [], [], []
    for f in images:
        p, err = await read_image(f)
        if err is not None:
            # satu berkas bermasalah tidak menggagalkan seluruh batch
            bad.append({"filename": f.filename or "unknown",
                        "alasan": json.loads(bytes(err.body).decode())["error"]})
            continue
        pils.append(citra_model(p))
        names.append(f.filename or "unknown")
    if not pils:
        return _error("Tidak ada gambar valid dalam batch.", failed=bad)

    mutu = [quality_assess(p) for p in pils]
    jalur = [q["recommend_clahe"] if paksa is None else paksa for q in mutu]
    logits = [0.0] * len(pils)
    for use_clahe, model in ((False, model_a), (True, model_b)):
        idx = [i for i, b in enumerate(jalur) if b == use_clahe]
        if idx:
            masuk = [apply_clahe_pil(pils[i]) if use_clahe else pils[i] for i in idx]
            for i, lg in zip(idx, _logits_batch(model, masuk)):
                logits[i] = float(lg)

    results, n_ich = [], 0
    for name, lg, b, q in zip(names, logits, jalur, mutu):
        r = _result(_prob_from_logit(lg, b), THRESHOLD_B if b else THRESHOLD_A)
        n_ich += r["hasICH"]
        results.append({"filename": name, "prediction": "ICH" if r["hasICH"] else "Normal", **r,
                        "model": "B (CLAHE)" if b else "A (tanpa CLAHE)", "clahe_applied": b,
                        "contrast": q["contrast"], "blur": q["blur"]})
    return {"count": len(results),
            "summary": {"ICH": n_ich, "Normal": len(results) - n_ich, "failed": len(bad),
                        "clahe": sum(jalur)},
            "routing": "gate per citra" if paksa is None else "satu jalur",
            "results": results, "failed": bad}


@app.post("/detect_patient")
async def detect_patient(images: List[UploadFile] = File(...)):
    """Satu seri CT dari SATU pasien. Pasien ditandai bila >= 3 irisan positif.

    Tidak ada probabilitas per pasien: yang diuji hanya aturan hitungannya."""
    if len(images) > PASIEN_MAKS_IRISAN:
        return _error(f"Maksimal {PASIEN_MAKS_IRISAN} irisan per pasien. Diterima: {len(images)}. "
                      "Pakai satu seri aksial saja.")
    irisan, posisi, gagal, ganda, dilihat = [], [], [], [], {}
    for i, f in enumerate(images):
        nama = f.filename or "unknown"
        pil, err = await read_image(f)
        if err is not None:
            gagal.append({"index": i, "filename": nama, "alasan": json.loads(bytes(err.body).decode())["error"]})
            continue
        try:
            g = siapkan_irisan(pil)
        except ValueError as e:
            gagal.append({"index": i, "filename": nama, "alasan": str(e)})
            continue
        # Berkas yang sama persis dihitung sekali, supaya satu irisan yang terunggah
        # tiga kali tidak memenuhi aturan >= 3.
        sidik = hashlib.sha256(g.tobytes()).hexdigest()
        if sidik in dilihat:
            ganda.append({"index": i, "filename": nama, "sama_dengan_index": dilihat[sidik]})
            continue
        dilihat[sidik] = i
        irisan.append(g)
        posisi.append((i, nama))
    if len(irisan) < PASIEN_MIN_IRISAN:
        return _error(f"Mode Per Pasien memerlukan satu seri utuh, minimal {PASIEN_MIN_IRISAN} irisan "
                      f"berbeda. Yang dapat dipakai: {len(irisan)}. Untuk beberapa citra saja, "
                      "gunakan mode Tunggal atau Bulk.", failed=gagal, duplicates=ganda)

    hasil = [{"index": i, "filename": nama, **r}
             for (i, nama), r in zip(posisi, await run_in_threadpool(prediksi_pasien, irisan))]
    n_pos = sum(r["hasICH"] for r in hasil)
    n_seri = len(images) - len(ganda)          # irisan rusak tetap bagian dari seri
    peringatan = []
    if n_seri > PASIEN_MAKS_TERUJI:
        peringatan.append(f"Seri ini berisi {n_seri} irisan, lebih panjang daripada seri yang pernah diuji "
                          f"(paling banyak {PASIEN_MAKS_TERUJI}). Makin banyak irisan, makin besar peluang alarm "
                          "palsu, dan angka kinerja di bawah belum tentu berlaku.")
    elif n_seri < PASIEN_MIN_TERUJI:
        peringatan.append(f"Seri ini berisi {n_seri} irisan, lebih pendek daripada seri yang pernah diuji "
                          f"(paling sedikit {PASIEN_MIN_TERUJI}). Pastikan seluruh irisan otak ikut terunggah: "
                          "perdarahan dapat terlewat, dan angka kinerja di bawah belum tentu berlaku.")
    return {"warnings": peringatan, "count": len(hasil), "positive_slices": n_pos, "min_positive": PASIEN_MIN_POSITIF,
            "patient_positive": n_pos >= PASIEN_MIN_POSITIF,
            "clahe_slices": sum(r["clahe_applied"] for r in hasil),
            "blurry_slices": sum(r["blurry"] for r in hasil),
            "config": {"gate_contrast": PASIEN_GATE_KONTRAS, "gate_blur": PASIEN_GATE_KETAJAMAN,
                       "threshold_a": THRESHOLD_A, "threshold_b": THRESHOLD_B},
            "performance": PASIEN_KINERJA, "results": hasil, "failed": gagal, "duplicates": ganda}


@app.post("/detect_gradcam")
async def detect_gradcam(image: UploadFile = File(...), apply_clahe: str = Form("false"),
                         per_pasien: str = Form("false")):
    """1 citra + Grad-CAM overlay. Model & input sesuai routing (A asli / B CLAHE).
    per_pasien=true -> citra disiapkan seperti di /detect_patient supaya inputnya sama."""
    pil, err = await read_image(image)
    if err:
        return err
    if str(per_pasien).lower() == "true":
        try:
            pil = Image.fromarray(siapkan_irisan(pil))
        except ValueError as e:
            return _error(str(e))
    else:
        pil = citra_model(pil)
    use_clahe = str(apply_clahe).lower() == "true"
    pil_in = apply_clahe_pil(pil) if use_clahe else pil
    model = model_b if use_clahe else model_a
    target = _target_b if use_clahe else _target_a
    thr = THRESHOLD_B if use_clahe else THRESHOLD_A

    x = preprocess(pil_in).unsqueeze(0).to(DEVICE)
    x.requires_grad_(True)
    cam, logit = compute_gradcam(x, model, target)
    if logit is None:
        prob = _prob_from_logit(_logit_one(model, pil_in), use_clahe)
    else:
        prob = _prob_from_logit(logit, use_clahe)
    out = _result(prob, thr)
    out["model"] = "B (CLAHE)" if use_clahe else "A (tanpa CLAHE)"
    out["clahe_applied"] = use_clahe
    if cam is not None:
        out["heatmap"] = make_overlay_b64(pil_in, cam)
        # Tindak lanjut masukan ahli: sebutkan perkiraan region anatomi yang
        # menjadi fokus model, bukan hanya menampilkan citranya.
        out["region"] = perkirakan_region(pil_in, cam)
    return out


@app.post("/clahe")
async def clahe_endpoint(image: UploadFile = File(...)):
    """Versi citra ter-CLAHE (untuk ditampilkan) + skor kontras sebelum/sesudah."""
    pil, err = await read_image(image)
    if err:
        return err
    img = ke_384(pil)               # sama dengan citra yang dinilai gate dan Model B
    contrast_before = float(img.std())
    enhanced = _clahe.apply(img)
    contrast_after = float(enhanced.std())
    return {"enhanced_image": _png_b64(enhanced),
            "contrast_before": round(contrast_before, 1),
            "contrast_after": round(contrast_after, 1)}