"""
Tes inference model deploy di lokal, pakai preprocessing yang PERSIS sama
dengan yang nanti dipakai di backend. Ambil beberapa gambar test asli,
cek apakah prediksinya cocok dengan label.
"""
import torch
import numpy as np
import cv2
from pathlib import Path
import pandas as pd
from PIL import Image
import torchvision.transforms as T

from model import build_model, get_normalization

DEPLOY_MODEL = "deploy_model/synapse_model.pt"
BACKBONE = "mnv4_hybrid_large"

# Ambil normalisasi yang sama dengan training
mean, std, img_size = get_normalization(BACKBONE)
print(f"Img size: {img_size}, mean: {mean}, std: {std}")

# ===== PREPROCESSING (harus PERSIS sama dengan backend nanti) =====
def preprocess(pil_image):
    """PIL Image (apapun) -> tensor siap model. Sama dengan pipeline training."""
    transform = T.Compose([
        T.Grayscale(num_output_channels=3),   # paksa grayscale -> 3 channel
        T.Resize((img_size, img_size)),        # 384x384
        T.ToTensor(),                          # [0,1], shape (3,H,W)
        T.Normalize(mean=mean, std=std),       # normalisasi ImageNet
    ])
    return transform(pil_image).unsqueeze(0)   # tambah batch dim

# ===== LOAD MODEL =====
device = "cuda" if torch.cuda.is_available() else "cpu"
model = build_model(BACKBONE, num_classes=1, pretrained=False)
model.load_state_dict(torch.load(DEPLOY_MODEL, map_location=device))
model.to(device).eval()
print(f"Model loaded ke {device}\n")

# ===== TES DI 10 GAMBAR TEST ASLI =====
df = pd.read_csv("data/processed_384/metadata.csv")
test_df = df[df["split"] == "test"].sample(10, random_state=1)

print("Tes 10 gambar test acak:")
print(f"{'File':<20} {'Asli':<8} {'Prediksi':<10} {'Prob':<8} {'Benar?'}")
print("-" * 60)
correct = 0
for _, row in test_df.iterrows():
    img_path = Path("data/processed_384/images") / row["filename"]
    pil = Image.open(img_path)
    x = preprocess(pil).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(model(x)).item()
    pred = "ICH" if prob >= 0.5 else "Normal"
    true = "ICH" if row["label"] == 1 else "Normal"
    ok = "✓" if pred == true else "✗"
    if pred == true: correct += 1
    print(f"{row['filename']:<20} {true:<8} {pred:<10} {prob*100:5.1f}%   {ok}")

print(f"\nBenar: {correct}/10")
print("Kalau 8-10 benar -> preprocessing & model SAMA dengan training. Aman deploy!")
print("Kalau 0-3 benar -> ada yang beda di preprocessing, JANGAN deploy dulu.")