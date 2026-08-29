r"""
gradcam_cases.py - Tabel "Interpretasi Hasil Grad-CAM" (TP / TN / FP / FN).

Untuk tiap jenis hasil prediksi (true positive, true negative, false positive,
false negative) script ini:
  1. mencari kasus nyata pada data uji,
  2. menghitung probabilitas prediksi model,
  3. membentuk Grad-CAM,
  4. MENGUKUR SECARA OBJEKTIF di mana panas heatmap jatuh, dengan membagi citra
     menjadi tiga wilayah berdasarkan intensitas citra CT ter-window otak:
        latar        : intensitas < --bg_max      (di luar kepala)
        parenkim     : --bg_max .. --bone_min     (jaringan otak, tempat lesi)
        tulang/hiperdens : > --bone_min           (kalvaria, kalsifikasi, artefak)
     lalu melaporkan proporsi MASSA CAM pada tiap wilayah.

     Dengan begitu kolom "Area heatmap" pada tabel laporan diisi angka, bukan
     kesan visual saja.

  5. menyimpan gambar panel (CT asli | overlay Grad-CAM) tiap kasus.

CATATAN: Grad-CAM dipakai sebagai alat interpretasi, BUKAN segmentasi. Proporsi
massa CAM menunjukkan ke mana model "melihat", bukan batas lesi sebenarnya.

Keluaran (results/gradcam_cases/<tag>/):
  <tag>_kasus.csv     - satu baris per kasus + proporsi wilayah
  <tag>_ringkas.csv   - rata-rata per jenis kasus (SIAP untuk tabel laporan)
  <tag>_gradcam.json
  panel_<jenis>_<n>.png

Contoh:
  py src/gradcam_cases.py --ckpt deploy_model/synapse_model.pt ^
      --csv data/processed_384/metadata.csv --img_dir data/processed_384/images ^
      --split test --per_case 3 --tag rsna_test
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from model import build_model, get_normalization

JENIS_KASUS = {
    "true_positive": ("True positive", "Perdarahan", "Perdarahan"),
    "true_negative": ("True negative", "Nonperdarahan", "Nonperdarahan"),
    "false_positive": ("False positive", "Nonperdarahan", "Perdarahan"),
    "false_negative": ("False negative", "Perdarahan", "Nonperdarahan"),
}


def preprocess(img, mean, std, img_size):
    if img.shape[0] != img_size or img.shape[1] != img_size:
        img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    rgb = np.repeat(img[None, ...], 3, axis=0).astype(np.float32) / 255.0
    mean = np.asarray(mean, np.float32).reshape(3, 1, 1)
    std = np.asarray(std, np.float32).reshape(3, 1, 1)
    return torch.from_numpy((rgb - mean) / std).unsqueeze(0)


def pick_target_layer(model, x):
    """Conv terakhir yang peta spasialnya masih bermakna (H antara 8 dan 24)."""
    info = []
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Conv2d):
            def mk(n):
                def hook(m, i, o):
                    if isinstance(o, torch.Tensor) and o.dim() == 4:
                        info.append((n, tuple(o.shape[1:])))
                return hook
            hooks.append(mod.register_forward_hook(mk(name)))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    good = [(n, s) for n, s in info if 8 <= s[1] <= 24]
    if not good:
        good = [(n, s) for n, s in info if s[1] > 1]
    if not good:
        raise SystemExit("Tidak ditemukan layer konvolusi dengan peta spasial.")
    return good[-1][0], good[-1][1]


def gradcam(model, layer, x):
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("v", o.detach()))
    h2 = layer.register_full_backward_hook(
        lambda m, gi, go: grads.__setitem__("v", go[0].detach()))
    logit = model(x)
    prob = torch.sigmoid(logit)[0, 0].item()
    model.zero_grad()
    logit[0, 0].backward()
    a, g = acts["v"][0], grads["v"][0]
    w = g.mean(dim=(1, 2))
    cam = torch.relu((w[:, None, None] * a).sum(0)).cpu().numpy()
    h1.remove()
    h2.remove()
    cam = np.maximum(cam, 0)
    rng = cam.max() - cam.min()
    cam = (cam - cam.min()) / (rng + 1e-8)
    return cam, prob


def region_masses(img, cam, bg_max, bone_min):
    """
    Proporsi massa CAM per wilayah + KONSENTRASI (massa dinormalisasi luas).

    Massa saja menyesatkan: latar di luar kepala menempati sebagian besar
    piksel, jadi massanya besar walau CAM di sana lemah. Konsentrasi
        k = (proporsi massa CAM) / (proporsi luas wilayah)
    bernilai 1 kalau perhatian model tersebar merata, > 1 kalau model memang
    memusat di wilayah itu, dan < 1 kalau wilayah itu justru diabaikan.
    """
    cam_r = np.maximum(cv2.resize(cam, (img.shape[1], img.shape[0])), 0)
    total = float(cam_r.sum()) + 1e-9
    n_pix = float(img.size)
    latar = img < bg_max
    tulang = img > bone_min
    parenkim = ~latar & ~tulang

    out = {}
    for nama, mask in [("latar", latar), ("parenkim", parenkim), ("tulang", tulang)]:
        massa = float(cam_r[mask].sum() / total)
        luas = float(mask.sum() / n_pix)
        out[f"cam_{nama}"] = massa
        out[f"luas_{nama}"] = luas
        out[f"konsentrasi_{nama}"] = float(massa / luas) if luas > 1e-9 else float("nan")
    return out


def deskripsi_area(m):
    """Kalimat singkat untuk kolom 'Area heatmap' pada tabel laporan."""
    kandidat = [("parenkim otak", m["konsentrasi_parenkim"], m["cam_parenkim"]),
                ("tulang/kalsifikasi/artefak", m["konsentrasi_tulang"], m["cam_tulang"]),
                ("latar di luar kepala", m["konsentrasi_latar"], m["cam_latar"])]
    kandidat_valid = [k for k in kandidat if np.isfinite(k[1])]
    dom = max(kandidat_valid, key=lambda kv: kv[1]) if kandidat_valid else kandidat[0]
    def k(v):
        return f"{v:.2f}".replace(".", ",") + "×"

    return (f"fokus pada {dom[0]} (konsentrasi {k(dom[1])}); konsentrasi "
            f"parenkim {k(m['konsentrasi_parenkim'])}, "
            f"tulang {k(m['konsentrasi_tulang'])}, "
            f"latar {k(m['konsentrasi_latar'])} "
            f"(massa CAM parenkim {m['cam_parenkim']*100:.0f}%)")


def overlay(img, cam):
    disp = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cam_r = cv2.resize(cam, (img.shape[1], img.shape[0]))
    cam_r = cv2.GaussianBlur(cam_r, (0, 0), sigmaX=4)
    heat = cv2.applyColorMap((cam_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(disp, 0.55, heat, 0.45, 0)
    return np.where(cam_r[..., None] > 0.35, blended, disp).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="deploy_model/synapse_model.pt")
    ap.add_argument("--backbone", default="mnv4_hybrid_large")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--scan", type=int, default=600,
                    help="Berapa citra yang dipindai untuk mencari tiap jenis kasus.")
    ap.add_argument("--per_case", type=int, default=3,
                    help="Jumlah contoh per jenis kasus (TP/TN/FP/FN).")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--bg_max", type=int, default=25)
    ap.add_argument("--bone_min", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/gradcam_cases")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean, std, img_size = get_normalization(args.backbone)

    model = build_model(args.backbone, num_classes=1, pretrained=False)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"] if isinstance(state, dict)
                          and "model" in state else state)
    model = model.to(device).eval()

    df = pd.read_csv(args.csv)
    if args.split != "all":
        df = df[df["split"] == args.split]
    df = df.sample(frac=1.0, random_state=args.seed).head(args.scan).reset_index(drop=True)

    img_dir = Path(args.img_dir)
    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # target layer ditentukan sekali dari citra pertama
    first = cv2.imread(str(img_dir / df.iloc[0]["filename"]), cv2.IMREAD_GRAYSCALE)
    tname, tshape = pick_target_layer(model, preprocess(first, mean, std, img_size).to(device))
    layer = dict(model.named_modules())[tname]
    print(f"Target layer Grad-CAM: {tname} {tshape}")

    buckets = {k: [] for k in JENIS_KASUS}
    rows = []
    for r in tqdm(df.itertuples(), total=len(df), desc="Mencari kasus"):
        if all(len(v) >= args.per_case for v in buckets.values()):
            break
        img = cv2.imread(str(img_dir / r.filename), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        x = preprocess(img, mean, std, img_size).to(device)
        with torch.no_grad():
            prob0 = torch.sigmoid(model(x))[0, 0].item()
        pred = int(prob0 >= args.threshold)
        y = int(r.label)
        jenis = ("true_positive" if (y == 1 and pred == 1) else
                 "true_negative" if (y == 0 and pred == 0) else
                 "false_positive" if (y == 0 and pred == 1) else "false_negative")
        if len(buckets[jenis]) >= args.per_case:
            continue

        cam, prob = gradcam(model, layer, x)
        img_r = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
        masses = region_masses(img_r, cam, args.bg_max, args.bone_min)
        idx = len(buckets[jenis]) + 1
        panel = np.hstack([cv2.cvtColor(img_r, cv2.COLOR_GRAY2BGR), overlay(img_r, cam)])
        cv2.putText(panel, f"{jenis} p={prob:.3f}", (6, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imwrite(str(out_dir / f"panel_{jenis}_{idx}.png"), panel)

        rec = {"jenis": jenis, "filename": r.filename, "label_aktual": y,
               "prediksi": pred, "probabilitas": float(prob), **masses,
               "area_heatmap": deskripsi_area(masses),
               "panel": f"panel_{jenis}_{idx}.png"}
        buckets[jenis].append(rec)
        rows.append(rec)

    kasus = pd.DataFrame(rows)
    if kasus.empty:
        raise SystemExit("Tidak ada kasus yang terkumpul.")
    kasus.to_csv(out_dir / f"{args.tag}_kasus.csv", index=False)

    ring_rows = []
    for k, (label, aktual, pred) in JENIS_KASUS.items():
        sub = kasus[kasus.jenis == k]
        if sub.empty:
            ring_rows.append({"kasus": label, "label_aktual": aktual,
                              "prediksi_model": pred, "n": 0,
                              "probabilitas": float("nan"),
                              "area_heatmap": "tidak ditemukan pada citra yang dipindai"})
            continue
        mcols = [c for c in sub.columns
                 if c.startswith(("cam_", "luas_", "konsentrasi_"))]
        m = {c: float(sub[c].mean()) for c in mcols}
        ring_rows.append({
            "kasus": label, "label_aktual": aktual, "prediksi_model": pred,
            "n": int(len(sub)),
            "probabilitas": float(sub["probabilitas"].mean()),
            **{c: m[c] for c in mcols},
            "area_heatmap": deskripsi_area(m),
        })
    ringkas = pd.DataFrame(ring_rows)
    ringkas.to_csv(out_dir / f"{args.tag}_ringkas.csv", index=False)

    (out_dir / f"{args.tag}_gradcam.json").write_text(json.dumps({
        "tag": args.tag, "ckpt": args.ckpt, "target_layer": tname,
        "target_shape": list(tshape), "threshold": args.threshold,
        "wilayah": {"latar": f"< {args.bg_max}",
                    "parenkim": f"{args.bg_max}-{args.bone_min}",
                    "tulang_hiperdens": f"> {args.bone_min}"},
        "kasus": json.loads(kasus.round(6).to_json(orient="records")),
        "ringkas": json.loads(ringkas.round(6).to_json(orient="records")),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 110)
    print(f"  INTERPRETASI HASIL GRAD-CAM  [{args.tag}]")
    print("=" * 110)
    print(f"  {'Kasus':<16}{'Label aktual':<16}{'Prediksi':<16}{'n':>3}"
          f"{'Probabilitas':>14}  Area heatmap")
    print("-" * 110)
    for r in ringkas.itertuples():
        p = "-" if not np.isfinite(r.probabilitas) else f"{r.probabilitas:.4f}"
        print(f"  {r.kasus:<16}{r.label_aktual:<16}{r.prediksi_model:<16}{r.n:>3}"
              f"{p:>14}  {r.area_heatmap}")
    print("=" * 110)
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
