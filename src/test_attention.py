"""
Visualisasi attention map dari layer Mobile-MQA di MobileNetV4-hybrid-large.
Lebih tepat untuk arsitektur attention dibanding Grad-CAM.
Tes lokal dulu: KIRI = CT asli, KANAN = attention overlay.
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


def find_attention_modules(model):
    """Cari blok MultiQueryAttention2d utama (bukan sub-modul seperti dropout)."""
    mods = []
    for name, m in model.named_modules():
        if type(m).__name__ == "MultiQueryAttention2d":
            mods.append((name, m))
    return mods

def main():
    out = Path("results/attention"); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(BACKBONE, num_classes=1, pretrained=False)
    model.load_state_dict(torch.load(DEPLOY_MODEL, map_location=device))
    model.to(device).eval()

    # 1) Inspeksi: apa saja modul attention & sub-modulnya
    print("=== Modul attention yang ditemukan ===")
    attn_mods = find_attention_modules(model)
    for name, m in attn_mods:
        print(f"  {name}  ({type(m).__name__})")
    print()

    if not attn_mods:
        print("Tidak ada modul attention terdeteksi. Stop.")
        return

    # Ambil blok attention TERAKHIR (paling dekat keputusan)
    target_name, target_mod = attn_mods[-1]
    print(f">>> Pakai blok attention: {target_name}\n")

    # Lihat struktur dalam blok attention ini
    print(f"=== Isi {target_name} ===")
    for sub_name, sub in target_mod.named_modules():
        if sub_name:
            print(f"  {sub_name}: {type(sub).__name__}")
    print()

    # 2) Hook: tangkap OUTPUT dari attn (peta fitur setelah attention)
    captured = {}
    def hook(mod, inp, out):
        captured["out"] = out.detach()
        if isinstance(inp, tuple) and len(inp) > 0:
            captured["in"] = inp[0].detach()
    h = target_mod.register_forward_hook(hook)

    # 3) Jalankan di beberapa gambar
    df = pd.read_csv("data/processed_384/metadata.csv")
    ich = df[(df.split == "test") & (df.label == 1)].sample(6, random_state=3)

    rows = []
    for _, r in ich.iterrows():
        pil = Image.open(Path("data/processed_384/images") / r["filename"])
        x = to_model(pil).unsqueeze(0).to(device)
        with torch.no_grad():
            logit = model(x)
        prob = torch.sigmoid(logit)[0, 0].item()

        feat = captured.get("out")
        print(f"  {r['filename']}: prob={prob*100:.1f}%, attn output shape={tuple(feat.shape)}")

        # Ubah peta fitur attention -> peta 2D (rata-rata magnitude antar channel)
        if feat.dim() == 4:                       # [1,C,H,W]
            amap = feat[0].abs().mean(0).cpu().numpy()
        elif feat.dim() == 3:                     # [1,N,C] -> token, reshape ke HxW
            t = feat[0].abs().mean(-1).cpu().numpy()
            s = int(np.sqrt(len(t)))
            amap = t[:s*s].reshape(s, s)
        else:
            amap = np.ones((12, 12))

        amap = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
        amap = amap ** 1.3

        disp = load_display(pil)
        amap_r = cv2.GaussianBlur(cv2.resize(amap, (disp.shape[1], disp.shape[0])), (0, 0), 5)
        heat = cv2.applyColorMap((amap_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
        mask = (amap_r[..., None] > 0.4)
        blended = cv2.addWeighted(disp, 0.55, heat, 0.45, 0)
        overlay = np.where(mask, blended, disp).astype(np.uint8)

        pair = np.hstack([disp, overlay])
        cv2.putText(pair, f"ICH {prob*100:.0f}%", (5, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        rows.append(pair)

    h.remove()
    cv2.imwrite(str(out / "attention_ich.png"), np.vstack(rows))
    print(f"\nTersimpan: {out / 'attention_ich.png'}")
    print("Buka file itu. Cek apakah area panas jatuh di otak (bukan tepi/tulang).")


if __name__ == "__main__":
    main()