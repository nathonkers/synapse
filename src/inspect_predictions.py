"""
Cross-check visual: tampilkan gambar CT test + prediksi model + label asli.
Untuk memastikan deteksi model benar-benar masuk akal (bukan cuma angka bagus dari script).

Output:
  - grid PNG berisi contoh prediksi (benar & salah) dengan gambar aslinya
  - daftar kasus yang salah prediksi (untuk dicek manual)
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import ICHDataset
from model import build_model, get_normalization


@torch.no_grad()
def predict_with_paths(model, ds, device, batch=8):
    """Prediksi semua gambar test, kembalikan label, probabilitas, dan nama file."""
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=4)
    ys, ps = [], []
    for b in dl:
        x = b["image"].to(device)
        ps.append(torch.sigmoid(model(x)).cpu().numpy().ravel())
        ys.append(b["label"].numpy().ravel())
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    fnames = ds.df["filename"].tolist()
    return y, p, fnames


def show_grid(ds, img_dir, indices, y, p, fnames, title, save_path):
    """Tampilkan grid gambar CT dengan prediksi vs label asli."""
    n = len(indices)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.2))
    axes = np.array(axes).ravel()

    for ax_i, idx in enumerate(indices):
        img = cv2.imread(str(Path(img_dir) / fnames[idx]), cv2.IMREAD_GRAYSCALE)
        true_label = "ICH" if y[idx] == 1 else "Normal"
        pred_label = "ICH" if p[idx] >= 0.5 else "Normal"
        correct = (y[idx] == 1) == (p[idx] >= 0.5)
        color = "green" if correct else "red"

        axes[ax_i].imshow(img, cmap="gray")
        axes[ax_i].set_title(
            f"Asli: {true_label}\nPrediksi: {pred_label} ({p[idx]*100:.0f}%)",
            color=color, fontsize=10, fontweight="bold",
        )
        axes[ax_i].axis("off")

    for ax_i in range(n, len(axes)):
        axes[ax_i].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Tersimpan: {save_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/processed_384/metadata.csv")
    ap.add_argument("--img_dir", default="data/processed_384/images")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--backbone", default="mnv4_hybrid_large")
    ap.add_argument("--out", default="results/inspect")
    ap.add_argument("--no_clahe", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    mean, std, img_size = get_normalization(args.backbone)
    ds = ICHDataset(args.csv, args.img_dir, "test", img_size, mean, std,
                    use_clahe_gate=not args.no_clahe, train=False)

    model = build_model(args.backbone, num_classes=1, pretrained=False).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    print("Menjalankan prediksi di test set...")
    y, p, fnames = predict_with_paths(model, ds, device)

    pred = (p >= 0.5).astype(int)
    correct_mask = (pred == y)
    wrong_mask = ~correct_mask

    # Pisahkan tiap kategori
    rng = np.random.default_rng(42)
    tp = np.where((y == 1) & (pred == 1))[0]  # benar deteksi perdarahan
    tn = np.where((y == 0) & (pred == 0))[0]  # benar deteksi normal
    fp = np.where((y == 0) & (pred == 1))[0]  # salah: normal dikira perdarahan
    fn = np.where((y == 1) & (pred == 0))[0]  # salah: perdarahan terlewat (BAHAYA)

    print(f"\nRingkasan {len(y)} gambar test:")
    print(f"  Benar total: {correct_mask.sum()} ({correct_mask.mean()*100:.1f}%)")
    print(f"  True Positive  (perdarahan terdeteksi): {len(tp)}")
    print(f"  True Negative  (normal benar):          {len(tn)}")
    print(f"  False Positive (normal dikira ICH):     {len(fp)}")
    print(f"  False Negative (perdarahan TERLEWAT):   {len(fn)}")

    def pick(arr, k=8):
        return rng.choice(arr, size=min(k, len(arr)), replace=False) if len(arr) else arr

    # Grid 1: prediksi BENAR (campuran TP + TN)
    correct_sample = np.concatenate([pick(tp, 4), pick(tn, 4)])
    if len(correct_sample):
        show_grid(ds, args.img_dir, correct_sample, y, p, fnames,
                  "Prediksi BENAR (hijau) - campuran perdarahan & normal",
                  out / "1_prediksi_benar.png")

    # Grid 2: prediksi SALAH (campuran FP + FN)
    wrong_sample = np.concatenate([pick(fp, 8), pick(fn, 8)])
    if len(wrong_sample):
        show_grid(ds, args.img_dir, wrong_sample, y, p, fnames,
                  "Prediksi SALAH (merah) - untuk dicek manual",
                  out / "2_prediksi_salah.png")

    # Grid 3: khusus False Negative (kasus paling berbahaya di medis)
    if len(fn):
        show_grid(ds, args.img_dir, pick(fn, 12), y, p, fnames,
                  "False Negative - perdarahan yang TERLEWAT (paling kritis)",
                  out / "3_false_negative.png")

    # Cek distribusi probabilitas (deteksi anomali)
    print(f"\nDistribusi probabilitas prediksi:")
    print(f"  Min: {p.min():.3f}  Max: {p.max():.3f}  Mean: {p.mean():.3f}")
    print(f"  Untuk kelas ICH (asli=1):    mean prob = {p[y==1].mean():.3f}")
    print(f"  Untuk kelas Normal (asli=0): mean prob = {p[y==0].mean():.3f}")
    print("  (Sehat jika: ICH mean > 0.5, Normal mean < 0.5, dan terpisah jelas)")

    plt.figure(figsize=(8, 4))
    plt.hist(p[y == 0], bins=40, alpha=0.6, label="Normal (asli)", color="teal")
    plt.hist(p[y == 1], bins=40, alpha=0.6, label="ICH (asli)", color="coral")
    plt.axvline(0.5, color="black", linestyle="--", label="Threshold 0.5")
    plt.xlabel("Probabilitas prediksi model")
    plt.ylabel("Jumlah gambar")
    plt.title("Distribusi prediksi: apakah model memisahkan 2 kelas dengan jelas?")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "4_distribusi_probabilitas.png", dpi=120)
    plt.close()
    print(f"  Tersimpan: {out / '4_distribusi_probabilitas.png'}")

    print(f"\nSelesai! Buka folder {out} dan periksa gambar-gambarnya secara manual.")


if __name__ == "__main__":
    main()