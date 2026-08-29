"""
calibrate_model_b.py - Kalibrasi probabilitas Model B (dilatih dengan CLAHE)
untuk deployment.

Kenapa perlu: skor mentah Model B terkompres (threshold optimal ~0.01-0.03),
sehingga "confidence" yang ditampilkan jadi tidak bermakna. Platt scaling
(regresi logistik pada logit -> label) mengembalikan kalibrasi sehingga
threshold ~0.5 dan confidence wajar.

Dijalankan pada RSNA VAL (held-out dari training) dengan CLAHE diterapkan ke
SEMUA citra (cocok dengan kondisi deployment Model B: CLAHE-all -> Model B).

Output 3 angka untuk ditempel ke app.py:
    CAL_A, CAL_B  -> prob_terkalibrasi = sigmoid(CAL_A * logit + CAL_B)
    THRESHOLD     -> ambang keputusan pada prob terkalibrasi (~0.5)

Jalankan:
  py src/calibrate_model_b.py
"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from torch.utils.data import DataLoader

from dataset import ICHDataset
from model import build_model, get_normalization

# --- konfigurasi (samakan dengan Model B) ---
CKPT = "checkpoints/hybrid_large_384_clahe/hybrid_large_384_clahe_best.pt"
BACKBONE = "mnv4_hybrid_large"
CSV = "data/processed_384/metadata.csv"
IMG_DIR = "data/processed_384/images"
SPLIT = "val"            # WAJIB val (held-out), BUKAN test (test dipakai untuk laporan)
TARGET_SENS = 0.90       # operating point alternatif (screening: sensitivity tinggi)


def metrics_at(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn + 1e-9)
    spec = tn / (tn + fp + 1e-9)
    return sens, spec, tp, tn, fp, fn


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    mean, std, img_size = get_normalization(BACKBONE)

    # CLAHE-all (cocok dengan deployment Model B)
    ds = ICHDataset(CSV, IMG_DIR, SPLIT, img_size, mean, std,
                    use_clahe_gate=False, clahe_all=True, train=False)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4)

    model = build_model(BACKBONE, num_classes=1, pretrained=False).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=False)["model"])
    model.eval()

    logits, ys = [], []
    with torch.no_grad():
        for b in dl:
            x = b["image"].to(device)
            logits.append(model(x).cpu().numpy().ravel())   # LOGIT mentah (pra-sigmoid)
            ys.append(b["label"].numpy().ravel())
    logit = np.concatenate(logits)
    y = np.concatenate(ys)

    raw_prob = 1.0 / (1.0 + np.exp(-logit))
    auc = roc_auc_score(y, raw_prob)

    # threshold mentah (Youden) - biasanya jauh dari 0.5 (bukti kalibrasi buruk)
    fpr, tpr, thr = roc_curve(y, raw_prob)
    j = int(np.argmax(tpr - fpr))
    raw_thr = float(thr[j])

    # --- Platt scaling: logistic regression logit -> label ---
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)  # regularisasi minimal
    lr.fit(logit.reshape(-1, 1), y)
    a = float(lr.coef_[0, 0]); b = float(lr.intercept_[0])
    cal_prob = 1.0 / (1.0 + np.exp(-(a * logit + b)))

    # threshold setelah kalibrasi (Youden) -> harusnya dekat 0.5
    fpr2, tpr2, thr2 = roc_curve(y, cal_prob)
    j2 = int(np.argmax(tpr2 - fpr2))
    cal_thr = float(thr2[j2])

    # threshold untuk target sensitivity (alternatif screening)
    mask = tpr2 >= TARGET_SENS
    thr_sens = float(thr2[int(np.argmax(mask))]) if mask.any() else cal_thr

    s_raw = metrics_at(y, raw_prob, 0.5)
    s_cal = metrics_at(y, cal_prob, cal_thr)

    print("\n" + "=" * 64)
    print("  KALIBRASI MODEL B (RSNA val, CLAHE-all)")
    print("=" * 64)
    print(f"  N val = {len(y)}  |  AUC = {auc:.4f}  (kalibrasi TIDAK mengubah AUC)")
    print("-" * 64)
    print(f"  SEBELUM kalibrasi:")
    print(f"    Youden threshold mentah = {raw_thr:.4f}  (jauh dari 0.5 = skor terkompres)")
    print(f"    @0.5: sens={s_raw[0]:.3f} spec={s_raw[1]:.3f}  <- kenapa @0.5 terlihat jelek")
    print("-" * 64)
    print(f"  SESUDAH Platt scaling:")
    print(f"    a (skala)   = {a:.6f}")
    print(f"    b (geser)   = {b:.6f}")
    print(f"    Youden threshold terkalibrasi = {cal_thr:.4f}  (dekat 0.5 = sehat)")
    print(f"    @{cal_thr:.3f}: sens={s_cal[0]:.3f} spec={s_cal[1]:.3f}")
    print(f"    (alternatif) threshold @sens {TARGET_SENS:.2f} = {thr_sens:.4f}")
    print("=" * 64)
    print("  >>> TEMPEL ANGKA INI KE app.py:")
    print(f"      CAL_A = {a:.6f}")
    print(f"      CAL_B = {b:.6f}")
    print(f"      THRESHOLD = {cal_thr:.4f}")
    print("=" * 64)
    print("  Catatan: kalibrasi ini berbasis RSNA. Sebut di paper bahwa threshold")
    print("  operasi dikalibrasi pada data validasi (RSNA). AUC tidak berubah.")
    print("=" * 64)


if __name__ == "__main__":
    main()