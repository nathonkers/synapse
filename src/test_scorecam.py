"""
Score-CAM: visualisasi TANPA gradien (lebih tahan terhadap gangguan attention).
Tiap peta fitur dijadikan masker, lalu diukur seberapa besar ia menaikkan skor ICH.
Lebih lambat dari Grad-CAM tapi sering lebih bersih di model hybrid.
KIRI = CT asli, KANAN = Score-CAM overlay.
"""
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from PIL import Image
import torchvision.transforms as T

from model import build_model, get_normalization

DEPLOY_MODEL = "deploy_model/synapse_model.pt"
BACKBONE = "mnv4_hybrid_large"
mean, std, img_size = get_normalization(BACKBONE)
TOPK = 64  # jumlah channel teratas yang diuji (lebih besar = lebih akurat tapi lambat)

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


def find_target(model, x):
    """Cari conv terakhir dengan peta spasial bermakna (H,W antara 8-24)."""
    cand = []
    hooks = []
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Conv2d):
            def mk(name):
                def hook(mod, i, o):
                    if isinstance(o, torch.Tensor) and o.dim() == 4 and 8 <= o.shape[2] <= 24:
                        cand.append(name)
                return hook
            hooks.append(m.register_forward_hook(mk(n)))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return cand[-1] if cand else None


@torch.no_grad()
def scorecam(model, target_layer, x, device):
    # 1) Ambil peta fitur dari target layer
    acts = {}
    h = target_layer.register_forward_hook(lambda m, i, o: acts.__setitem__('v', o.detach()))
    base_logit = model(x)
    base_prob = torch.sigmoid(base_logit)[0, 0].item()
    h.remove()

    A = acts['v'][0]                       # [C,H,W]
    C = A.shape[0]

    # 2) Pilih TOPK channel paling aktif (biar cepat)
    act_strength = A.view(C, -1).mean(1)
    topk = torch.topk(act_strength, min(TOPK, C)).indices

    # 3) Tiap channel -> upsample jadi masker -> tempel ke input -> ukur skor
    scores = []
    masks = []
    for idx in topk:
        m = A[idx][None, None]             # [1,1,H,W]
        m = F.interpolate(m, size=(img_size, img_size), mode="bilinear", align_corners=False)
        m = (m - m.min()) / (m.max() - m.min() + 1e-8)
        masked = x * m                     # tempelkan masker ke input ternormalisasi
        logit = model(masked)
        scores.append(torch.sigmoid(logit)[0, 0].item())
        masks.append(m[0, 0].cpu().numpy())

    scores = np.array(scores)
    scores = np.maximum(scores, 0)
    if scores.sum() < 1e-8:
        scores = np.ones_like(scores)
    # 4) CAM = jumlah masker berbobot skor
    cam = np.zeros((img_size, img_size), dtype=np.float32)
    for s, mk_ in zip(scores, masks):
        cam += s * mk_
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cam ** 1.5
    return cam, base_prob


def overlay(display_bgr, cam):
    cam_r = cv2.GaussianBlur(cam, (0, 0), sigmaX=5)
    heat = cv2.applyColorMap((cam_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
    mask = (cam_r[..., None] > 0.4)
    blended = cv2.addWeighted(display_bgr, 0.55, heat, 0.45, 0)
    return np.where(mask, blended, display_bgr).astype(np.uint8)


def main():
    out = Path("results/scorecam"); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(BACKBONE, num_classes=1, pretrained=False)
    model.load_state_dict(torch.load(DEPLOY_MODEL, map_location=device))
    model.to(device).eval()

    df = pd.read_csv("data/processed_384/metadata.csv")
    x0 = to_model(Image.open(Path("data/processed_384/images") /
                  df[(df.split == "test") & (df.label == 1)].iloc[0]["filename"])).unsqueeze(0).to(device)
    target_name = find_target(model, x0)
    target = dict(model.named_modules())[target_name]
    print(f">>> Target layer: {target_name}")
    print(f">>> Menguji {TOPK} channel teratas per gambar (Score-CAM, agak lambat)...\n")

    ich = df[(df.split == "test") & (df.label == 1)].sample(6, random_state=3)
    rows = []
    for i, (_, r) in enumerate(ich.iterrows(), 1):
        pil = Image.open(Path("data/processed_384/images") / r["filename"])
        x = to_model(pil).unsqueeze(0).to(device)
        cam, prob = scorecam(model, target, x, device)
        disp = load_display(pil)
        pair = np.hstack([disp, overlay(disp, cam)])
        cv2.putText(pair, f"ICH {prob*100:.0f}%", (5, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        rows.append(pair)
        print(f"  [{i}/6] {r['filename']}: prob={prob*100:.1f}%")

    cv2.imwrite(str(out / "scorecam_ich.png"), np.vstack(rows))
    print(f"\nTersimpan: {out / 'scorecam_ich.png'}")
    print("Cek apakah area panas jatuh di otak/perdarahan (bukan tepi/tulang/background).")


if __name__ == "__main__":
    main()