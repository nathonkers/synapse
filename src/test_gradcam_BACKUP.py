"""
Grad-CAM v2: pilih target layer dengan peta spasial bermakna (bukan 1x1 conv
paling ujung di model hybrid), + heatmap fokus (biru->kuning->merah).
KIRI = CT asli, KANAN = Grad-CAM overlay.
"""
from pathlib import Path
import cv2
import numpy as np
import torch
import pandas as pd
from PIL import Image
import torchvision.transforms as T

from model import build_model, get_normalization

DEPLOY_MODEL = "deploy_model/synapse_model.pt"
BACKBONE = "mnv4_hybrid_large"
mean, std, img_size = get_normalization(BACKBONE)

to_model = T.Compose([
    T.Grayscale(num_output_channels=3),
    T.Resize((img_size, img_size)),
    T.ToTensor(),
    T.Normalize(mean=mean, std=std),
])


def load_display(pil):
    g = T.Compose([T.Grayscale(3), T.Resize((img_size, img_size)), T.ToTensor()])(pil)
    arr = (g.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def list_conv_layers(model, x):
    """Tampilkan SEMUA conv + ukuran peta spasial output-nya (untuk pilih target)."""
    info = []
    hooks = []
    convs = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Conv2d)]
    for n, m in convs:
        def mk(name):
            def hook(mod, i, o):
                if isinstance(o, torch.Tensor) and o.dim() == 4:
                    info.append((name, tuple(o.shape[1:])))  # (C,H,W)
            return hook
        hooks.append(m.register_forward_hook(mk(n)))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return info


def gradcam(model, target_layer, x):
    acts, grads = {}, {}
    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.__setitem__('v', o.detach()))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__('v', go[0].detach()))
    logit = model(x)
    prob = torch.sigmoid(logit)[0, 0].item()
    model.zero_grad()
    logit[0, 0].backward()
    a, g = acts['v'][0], grads['v'][0]
    w = g.mean(dim=(1, 2))
    cam = torch.relu((w[:, None, None] * a).sum(0))
    cam = cam.cpu().numpy()
    h1.remove(); h2.remove()
    # normalisasi + sedikit gamma biar area panas lebih menonjol
    cam = np.maximum(cam, 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cam ** 1.5
    return cam, prob


def overlay(display_bgr, cam):
    cam_r = cv2.resize(cam, (display_bgr.shape[1], display_bgr.shape[0]))
    cam_r = cv2.GaussianBlur(cam_r, (0, 0), sigmaX=4)
    heat = cv2.applyColorMap((cam_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
    # hanya tampilkan heat di area yang cukup panas (mask), sisanya CT asli
    mask = (cam_r[..., None] > 0.35)
    blended = cv2.addWeighted(display_bgr, 0.55, heat, 0.45, 0)
    return np.where(mask, blended, display_bgr).astype(np.uint8)


def main():
    out = Path("results/gradcam"); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(BACKBONE, num_classes=1, pretrained=False)
    model.load_state_dict(torch.load(DEPLOY_MODEL, map_location=device))
    model.to(device).eval()

    # 1) Lihat kandidat layer dulu
    df = pd.read_csv("data/processed_384/metadata.csv")
    sample = df[(df.split == "test") & (df.label == 1)].iloc[0]
    x0 = to_model(Image.open(Path("data/processed_384/images") / sample["filename"])).unsqueeze(0).to(device)
    layers = list_conv_layers(model, x0)

    print("=== Kandidat layer (nama : C,H,W) — cari yang H,W sekitar 12-24 ===")
    # tampilkan yang spasialnya bagus untuk Grad-CAM (tidak 1x1, tidak terlalu besar)
    good = [(n, s) for n, s in layers if 8 <= s[1] <= 24]
    for n, s in good[-8:]:
        print(f"  {n}  ->  {s}")
    if not good:
        print("  (tidak ketemu ideal, pakai conv terakhir non-1x1)")
        good = [(n, s) for n, s in layers if s[1] > 1]

    # pilih layer "bagus" paling akhir (paling dekat keputusan tapi masih spasial)
    target_name = good[-1][0]
    target = dict(model.named_modules())[target_name]
    print(f"\n>>> Pakai target layer: {target_name} {good[-1][1]}\n")

    # 2) Grad-CAM untuk 6 gambar ICH
    ich = df[(df.split == "test") & (df.label == 1)].sample(6, random_state=3)
    rows = []
    for _, r in ich.iterrows():
        pil = Image.open(Path("data/processed_384/images") / r["filename"])
        x = to_model(pil).unsqueeze(0).to(device)
        cam, prob = gradcam(model, target, x)
        disp = load_display(pil)
        pair = np.hstack([disp, overlay(disp, cam)])
        cv2.putText(pair, f"ICH {prob*100:.0f}%", (5, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        rows.append(pair)
        print(f"  {r['filename']}: prob={prob*100:.1f}%")

    cv2.imwrite(str(out / "gradcam_ich.png"), np.vstack(rows))
    print(f"\nTersimpan: {out / 'gradcam_ich.png'}")


if __name__ == "__main__":
    main()