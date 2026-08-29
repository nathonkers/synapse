r"""
eval_conditions.py - Evaluasi Stage 2 (MobileNetV4) pada TIGA KONDISI CITRA.

Menghasilkan data untuk empat tabel Bab 4:
  (1) Performa MobileNetV4 pada Berbagai Kondisi Citra
      accuracy, sensitivity, specificity, precision, recall, F1, AUC, AUPRC
  (2) Confusion matrix per kondisi (TP/TN/FP/FN + total kesalahan)
  (3) Analisis ROC dan AUC (AUC, IK 95% bootstrap, threshold, sens, spec)
  (4) Dampak CLAHE terhadap performa (perubahan absolut & persentase)

TIGA KONDISI (citra yang SAMA, jadi perbandingannya berpasangan):
  1. Citra berkualitas baik (kontrol)  -> citra uji yang lolos quality gate
  2. Citra rendah tanpa CLAHE          -> kondisi 1 yang didegradasi terkontrol
  3. Citra rendah setelah CLAHE        -> kondisi 2 + CLAHE

ROUTING MODEL MENGIKUTI SISTEM YANG DI-DEPLOY (deploy_model/app.py):
  jalur tanpa CLAHE -> Model A (dilatih tanpa CLAHE), ambang 0,5
  jalur dengan CLAHE-> Model B (dilatih dengan CLAHE-all), probabilitas
                       dikalibrasi Platt lalu diambang di THRESHOLD_B
  Dengan begitu tiap model selalu menerima input yang cocok dengan kondisi
  pelatihannya - tidak ada train/inference mismatch.
  Pakai --single_model kalau ingin memakai satu model untuk ketiga kondisi.

UJI STATISTIK AUC: bootstrap berpasangan (resample citra, bukan prediksi),
melaporkan IK 95% tiap AUC dan IK 95% selisih AUC + nilai p dua sisi.

Keluaran (results/stage2_kondisi/<tag>/):
  <tag>_probs.npz         - label & probabilitas tiap kondisi (untuk analisis ulang)
  <tag>_performa.csv      - Tabel (1)
  <tag>_confusion.csv     - Tabel (2)
  <tag>_roc.csv           - Tabel (3)
  <tag>_dampak.csv        - Tabel (4)
  <tag>_kondisi.json      - semuanya dalam satu berkas
  <tag>_roc.png           - kurva ROC tiga kondisi dalam satu sumbu

Contoh:
  py src/eval_conditions.py ^
      --ckpt_a checkpoints/hybrid_large_384_reg/hybrid_large_384_reg_best.pt ^
      --ckpt_b checkpoints/hybrid_large_384_clahe/hybrid_large_384_clahe_best.pt ^
      --csv data/processed_384/metadata.csv --img_dir data/processed_384/images ^
      --split test --tag rsna_test
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             roc_auc_score, roc_curve)
from tqdm import tqdm

from degrade import apply_clahe, degrade
from model import build_model, get_normalization
from quality_gate import REFERENCE_BLUR_MIN, REFERENCE_CONTRAST_MIN

# Kalibrasi Platt Model B - HARUS sama dengan deploy_model/app.py
CAL_A, CAL_B = 0.464685, 1.825964
THRESHOLD_A_DEFAULT = 0.5
THRESHOLD_B_DEFAULT = 0.3107

KONDISI_LABEL = {
    "kontrol": "Citra berkualitas baik (kontrol)",
    "degradasi": "Citra rendah tanpa CLAHE",
    "clahe": "Citra rendah setelah CLAHE",
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def is_good_reference(img, blur_t, contrast_t):
    return (float(img.std()) >= contrast_t
            and float(cv2.Laplacian(img, cv2.CV_64F).var()) >= blur_t)


def load_model(ckpt, backbone, device):
    m = build_model(backbone, num_classes=1, pretrained=False).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    m.load_state_dict(state["model"] if "model" in state else state)
    return m.eval()


@torch.no_grad()
def predict_logits(model, imgs, mean, std, img_size, device, batch=16, desc=""):
    """Prediksi logit untuk daftar citra grayscale uint8."""
    mean = np.asarray(mean, np.float32).reshape(3, 1, 1)
    std = np.asarray(std, np.float32).reshape(3, 1, 1)
    out = []
    for i in tqdm(range(0, len(imgs), batch), desc=desc, leave=False):
        chunk = imgs[i:i + batch]
        xs = []
        for im in chunk:
            if im.shape[0] != img_size or im.shape[1] != img_size:
                im = cv2.resize(im, (img_size, img_size), interpolation=cv2.INTER_AREA)
            rgb = np.repeat(im[None, ...], 3, axis=0).astype(np.float32) / 255.0
            xs.append((rgb - mean) / std)
        x = torch.from_numpy(np.stack(xs)).to(device)
        out.append(model(x).float().cpu().numpy().ravel())
    return np.concatenate(out)


def metrics_at(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else 0.0
    return {
        "threshold": float(thr),
        "accuracy": float((tp + tn) / len(y)),
        "sensitivity": float(sens), "specificity": float(spec),
        "precision": float(prec), "recall": float(sens), "f1": float(f1),
        "auc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "total_kesalahan": int(fp + fn),
    }


def bootstrap_auc(y, probs, n_boot=2000, seed=42):
    """
    Bootstrap BERPASANGAN: resample indeks citra sekali, lalu hitung AUC tiap
    kondisi pada resample yang sama. Menjaga korelasi antar kondisi sehingga
    IK selisih AUC valid.

    probs: dict {nama_kondisi: array probabilitas}
    Return: (ci per kondisi, ci selisih + p untuk tiap pasangan)
    """
    rng = np.random.default_rng(seed)
    names = list(probs)
    n = len(y)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    draws = {k: [] for k in names}
    for _ in range(n_boot):
        # stratified: pertahankan jumlah positif & negatif
        bi = np.concatenate([rng.choice(idx_pos, len(idx_pos), replace=True),
                             rng.choice(idx_neg, len(idx_neg), replace=True)])
        yb = y[bi]
        if len(np.unique(yb)) < 2:
            continue
        for k in names:
            draws[k].append(roc_auc_score(yb, probs[k][bi]))
    ci = {k: [float(np.percentile(draws[k], 2.5)),
              float(np.percentile(draws[k], 97.5))] for k in names}
    pairs = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            d = np.asarray(draws[b]) - np.asarray(draws[a])
            p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
            pairs[f"{b}_minus_{a}"] = {
                "selisih_auc": float(roc_auc_score(y, probs[b]) - roc_auc_score(y, probs[a])),
                "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                "p_dua_sisi": float(min(1.0, p)),
            }
    return ci, pairs, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_a", required=True, help="Model A (dilatih tanpa CLAHE).")
    ap.add_argument("--ckpt_b", default=None,
                    help="Model B (dilatih dengan CLAHE). Kosong = pakai Model A "
                         "untuk jalur CLAHE juga.")
    ap.add_argument("--single_model", action="store_true",
                    help="Pakai Model A untuk ketiga kondisi (tanpa routing).")
    ap.add_argument("--backbone", default="mnv4_hybrid_large")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--sample", type=int, default=0,
                    help="0 = semua citra uji yang lolos quality gate.")
    ap.add_argument("--degradation", default="contrast")
    ap.add_argument("--grade", default="sedang", help="ringan | sedang | berat")
    ap.add_argument("--clip", type=float, default=2.0)
    ap.add_argument("--tile", type=int, default=8)
    ap.add_argument("--thr_a", type=float, default=THRESHOLD_A_DEFAULT)
    ap.add_argument("--thr_b", type=float, default=THRESHOLD_B_DEFAULT)
    ap.add_argument("--no_platt", action="store_true",
                    help="Jangan kalibrasi Platt pada Model B.")
    ap.add_argument("--blur_thresh", type=float, default=REFERENCE_BLUR_MIN,
                    help="Syarat KETAJAMAN citra referensi (bukan ambang gate).")
    ap.add_argument("--contrast_thresh", type=float, default=REFERENCE_CONTRAST_MIN,
                    help="Syarat KONTRAS citra referensi (bukan ambang gate).")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/stage2_kondisi")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean, std, img_size = get_normalization(args.backbone)
    print(f"Device: {device} | backbone: {args.backbone} ({img_size}px)")

    # ---------- kumpulkan citra uji berkualitas baik ----------
    df = pd.read_csv(args.csv).copy()
    if args.split != "all":
        if "split" not in df.columns:
            raise ValueError(f"{args.csv} tidak punya kolom 'split'. Pakai --split all.")
        df = df[df["split"] == args.split].reset_index(drop=True)
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    img_dir = Path(args.img_dir)
    imgs, labels, names = [], [], []
    print(f"Menyaring citra uji berkualitas baik dari {len(df):,} citra split "
          f"'{args.split}'...")
    for r in tqdm(df.itertuples(), total=len(df), desc="Menyaring"):
        im = cv2.imread(str(img_dir / r.filename), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        if is_good_reference(im, args.blur_thresh, args.contrast_thresh):
            imgs.append(im)
            labels.append(int(r.label))
            names.append(r.filename)
        if args.sample and len(imgs) >= args.sample:
            break

    y = np.asarray(labels)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise SystemExit("Butuh dua kelas. Longgarkan ambang atau perbesar sampel.")
    print(f"  -> {len(imgs)} citra ({n_pos} perdarahan / {n_neg} non-perdarahan)")

    # ---------- bangun tiga kondisi ----------
    print(f"Membentuk kondisi: degradasi '{args.degradation}' tingkat '{args.grade}', "
          f"CLAHE clip={args.clip:g} tile={args.tile}x{args.tile}")
    deg_imgs = [degrade(im, args.degradation, args.grade, seed=args.seed + i)
                for i, im in enumerate(imgs)]
    clahe_imgs = [apply_clahe(im, args.clip, args.tile) for im in deg_imgs]

    # ---------- inferensi ----------
    model_a = load_model(args.ckpt_a, args.backbone, device)
    if args.single_model or not args.ckpt_b:
        model_b, pakai_b = model_a, False
    else:
        model_b, pakai_b = load_model(args.ckpt_b, args.backbone, device), True

    lg_ctrl = predict_logits(model_a, imgs, mean, std, img_size, device,
                             args.batch, "kontrol")
    lg_deg = predict_logits(model_a, deg_imgs, mean, std, img_size, device,
                            args.batch, "degradasi")
    lg_clahe = predict_logits(model_b, clahe_imgs, mean, std, img_size, device,
                              args.batch, "clahe")

    p_ctrl = sigmoid(lg_ctrl)
    p_deg = sigmoid(lg_deg)
    if pakai_b and not args.no_platt:
        p_clahe = sigmoid(CAL_A * lg_clahe + CAL_B)
        thr_clahe = args.thr_b
        catatan_clahe = (f"Model B + kalibrasi Platt (a={CAL_A}, b={CAL_B}), "
                         f"ambang {thr_clahe}")
    else:
        p_clahe = sigmoid(lg_clahe)
        thr_clahe = args.thr_a
        catatan_clahe = f"Model {'B' if pakai_b else 'A'} tanpa kalibrasi, ambang {thr_clahe}"

    probs = {"kontrol": p_ctrl, "degradasi": p_deg, "clahe": p_clahe}
    thrs = {"kontrol": args.thr_a, "degradasi": args.thr_a, "clahe": thr_clahe}

    # ---------- metrik per kondisi ----------
    perf = {k: metrics_at(y, probs[k], thrs[k]) for k in probs}

    # ---------- bootstrap AUC ----------
    print(f"Bootstrap AUC berpasangan ({args.n_boot} ulangan)...")
    ci, pairs, _ = bootstrap_auc(y, probs, args.n_boot, args.seed)

    # ---------- titik operasi Youden per kondisi (untuk tabel ROC) ----------
    youden = {}
    for k in probs:
        fpr, tpr, t = roc_curve(y, probs[k])
        j = int(np.argmax(tpr - fpr))
        youden[k] = {"threshold": float(t[j]), "sensitivity": float(tpr[j]),
                     "specificity": float(1 - fpr[j])}

    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{args.tag}_probs.npz", y=y, names=np.array(names),
             **{f"p_{k}": v for k, v in probs.items()})

    # ---------- Tabel (1) performa ----------
    order = ["kontrol", "degradasi", "clahe"]
    tab_perf = pd.DataFrame([{
        "kondisi": KONDISI_LABEL[k], "key": k,
        **{m: perf[k][m] for m in ["accuracy", "sensitivity", "specificity",
                                   "precision", "recall", "f1", "auc", "auprc"]}
    } for k in order])
    # baris selisih
    for a, b, nama in [("degradasi", "clahe", "Selisih: sebelum vs setelah CLAHE"),
                       ("kontrol", "clahe", "Selisih: citra baik vs setelah CLAHE")]:
        tab_perf.loc[len(tab_perf)] = {
            "kondisi": nama, "key": f"delta_{b}_{a}",
            **{m: perf[b][m] - perf[a][m] for m in ["accuracy", "sensitivity",
                                                    "specificity", "precision",
                                                    "recall", "f1", "auc", "auprc"]}
        }
    tab_perf.to_csv(out_dir / f"{args.tag}_performa.csv", index=False)

    # ---------- Tabel (2) confusion matrix ----------
    conf_rows = []
    for jenis, key in [("False positive", "fp"), ("False negative", "fn"),
                       ("True positive", "tp"), ("True negative", "tn"),
                       ("Total kesalahan", "total_kesalahan")]:
        d = {"jenis_kesalahan": jenis}
        for k in order:
            d[k] = perf[k][key]
        d["perubahan_clahe_vs_degradasi"] = perf["clahe"][key] - perf["degradasi"][key]
        conf_rows.append(d)
    tab_conf = pd.DataFrame(conf_rows)
    tab_conf.to_csv(out_dir / f"{args.tag}_confusion.csv", index=False)

    # ---------- Tabel (3) ROC/AUC ----------
    tab_roc = pd.DataFrame([{
        "kondisi": KONDISI_LABEL[k], "key": k,
        "auc": perf[k]["auc"], "ci95_bawah": ci[k][0], "ci95_atas": ci[k][1],
        "threshold_terpilih": thrs[k],
        "sensitivity": perf[k]["sensitivity"], "specificity": perf[k]["specificity"],
        "threshold_youden": youden[k]["threshold"],
        "sensitivity_youden": youden[k]["sensitivity"],
        "specificity_youden": youden[k]["specificity"],
    } for k in order])
    tab_roc.to_csv(out_dir / f"{args.tag}_roc.csv", index=False)

    # ---------- Tabel (4) dampak CLAHE ----------
    dampak = []
    for m, label in [("accuracy", "Accuracy"), ("sensitivity", "Sensitivity"),
                     ("specificity", "Specificity"), ("precision", "Precision"),
                     ("f1", "F1-score"), ("auc", "AUC")]:
        b, a = perf["degradasi"][m], perf["clahe"][m]
        dampak.append({"metrik": label, "tanpa_clahe": b, "setelah_clahe": a,
                       "perubahan_absolut": a - b,
                       "perubahan_persen": (a - b) / b * 100 if b else float("nan"),
                       "interpretasi": "meningkat" if a > b else
                                       ("menurun" if a < b else "tetap")})
    b, a = perf["degradasi"]["fn"], perf["clahe"]["fn"]
    dampak.append({"metrik": "False negative", "tanpa_clahe": b, "setelah_clahe": a,
                   "perubahan_absolut": a - b,
                   "perubahan_persen": (a - b) / b * 100 if b else float("nan"),
                   "interpretasi": "menurun (membaik)" if a < b else
                                   ("meningkat (memburuk)" if a > b else "tetap")})
    tab_dampak = pd.DataFrame(dampak)
    tab_dampak.to_csv(out_dir / f"{args.tag}_dampak.csv", index=False)

    # ---------- JSON ----------
    payload = {
        "tag": args.tag, "csv": args.csv, "split": args.split,
        "backbone": args.backbone, "ckpt_a": args.ckpt_a, "ckpt_b": args.ckpt_b,
        "routing": ("Model A untuk jalur tanpa CLAHE, Model B untuk jalur CLAHE"
                    if pakai_b else "Model A untuk seluruh kondisi"),
        "catatan_kalibrasi_clahe": catatan_clahe,
        "n_samples": int(len(y)), "n_positive": n_pos, "n_negative": n_neg,
        "degradasi": {"jenis": args.degradation, "tingkat": args.grade},
        "clahe": {"clip_limit": args.clip, "tile_grid_size": f"{args.tile}x{args.tile}"},
        "performa": {k: perf[k] for k in order},
        "auc_ci95": ci,
        "perbandingan_auc": pairs,
        "titik_youden": youden,
        "tabel_performa": json.loads(tab_perf.round(6).to_json(orient="records")),
        "tabel_confusion": json.loads(tab_conf.to_json(orient="records")),
        "tabel_roc": json.loads(tab_roc.round(6).to_json(orient="records")),
        "tabel_dampak": json.loads(tab_dampak.round(6).to_json(orient="records")),
    }
    (out_dir / f"{args.tag}_kondisi.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------- kurva ROC ----------
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    for k, color in zip(order, ["#264653", "#e76f51", "#2a9d8f"]):
        fpr, tpr, _ = roc_curve(y, probs[k])
        ax.plot(fpr, tpr, lw=2, color=color,
                label=f"{KONDISI_LABEL[k]}\nAUC = {perf[k]['auc']:.4f} "
                      f"[{ci[k][0]:.4f}-{ci[k][1]:.4f}]")
    ax.plot([0, 1], [0, 1], ls="--", color="gray", alpha=0.6)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(f"Kurva ROC MobileNetV4 pada tiga kondisi citra\n(n = {len(y)}, "
                 f"degradasi {args.degradation} {args.grade})", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"{args.tag}_roc.png", dpi=150)
    plt.close(fig)

    # ---------- cetak ----------
    print("\n" + "=" * 112)
    print(f"  (1) PERFORMA MOBILENETV4 PADA BERBAGAI KONDISI CITRA  [{args.tag}]")
    print(f"      n = {len(y)} ({n_pos} perdarahan / {n_neg} non) | "
          f"degradasi {args.degradation}-{args.grade}")
    print("=" * 112)
    print(f"  {'Kondisi':<36}{'Acc':>8}{'Sens':>8}{'Spec':>8}{'Prec':>8}"
          f"{'F1':>8}{'AUC':>9}{'AUPRC':>9}")
    print("-" * 112)
    for r in tab_perf.itertuples():
        print(f"  {r.kondisi:<36}{r.accuracy:>8.4f}{r.sensitivity:>8.4f}"
              f"{r.specificity:>8.4f}{r.precision:>8.4f}{r.f1:>8.4f}"
              f"{r.auc:>9.4f}{r.auprc:>9.4f}")

    print("\n" + "=" * 100)
    print("  (2) CONFUSION MATRIX PER KONDISI")
    print("=" * 100)
    print(f"  {'Jenis':<20}{'Kontrol':>12}{'Tanpa CLAHE':>14}{'Setelah CLAHE':>16}"
          f"{'Perubahan':>14}")
    print("-" * 100)
    for r in tab_conf.itertuples():
        print(f"  {r.jenis_kesalahan:<20}{r.kontrol:>12}{r.degradasi:>14}"
              f"{r.clahe:>16}{r.perubahan_clahe_vs_degradasi:>+14}")

    print("\n" + "=" * 100)
    print("  (3) ANALISIS ROC DAN AUC")
    print("=" * 100)
    for r in tab_roc.itertuples():
        print(f"  {r.kondisi:<36} AUC {r.auc:.4f}  IK95% [{r.ci95_bawah:.4f}; "
              f"{r.ci95_atas:.4f}]  thr {r.threshold_terpilih:.4f}  "
              f"sens {r.sensitivity:.4f}  spec {r.specificity:.4f}")
    print("-" * 100)
    for name, d in pairs.items():
        print(f"  {name:<28} selisih AUC {d['selisih_auc']:+.4f}  "
              f"IK95% [{d['ci95'][0]:+.4f}; {d['ci95'][1]:+.4f}]  "
              f"p = {d['p_dua_sisi']:.4f}")

    print("\n" + "=" * 100)
    print("  (4) DAMPAK CLAHE TERHADAP PERFORMA")
    print("=" * 100)
    print(f"  {'Metrik':<18}{'Tanpa CLAHE':>14}{'Setelah CLAHE':>16}"
          f"{'Abs':>12}{'Persen':>12}  Interpretasi")
    print("-" * 100)
    for r in tab_dampak.itertuples():
        print(f"  {r.metrik:<18}{r.tanpa_clahe:>14.4f}{r.setelah_clahe:>16.4f}"
              f"{r.perubahan_absolut:>+12.4f}{r.perubahan_persen:>+11.2f}%  "
              f"{r.interpretasi}")
    print("=" * 100)
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
