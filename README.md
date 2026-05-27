# Synapse

**Web-Based Two-Stage AI System Berbasis CLAHE dan MobileNetV4 untuk Peningkatan Kontras dan Deteksi Perdarahan Intrakranial pada Citra CT Scan Otak yang Berkualitas Rendah (Foggy/Blur)**

Sistem AI dua tahap untuk deteksi perdarahan intrakranial (ICH) pada citra CT scan otak, dengan preprocessing CLAHE adaptif untuk citra berkualitas rendah.

## Demo

- **Frontend**: [synapseamq2026.com](https://synapseamq2026.com)
- **Backend API**: [nathong-synapse-backend.hf.space](https://nathong-synapse-backend.hf.space)

## Arsitektur

Upload CT Scan
│
▼
┌─────────────────────────┐
│  Stage 1: Quality Gate  │
│  Variance of Laplacian  │
│  + Standard Deviation   │
└─────────────────────────┘
│
├── Baik ─────────────────┐
│                         │
▼                         │
┌─────────────────┐       │
│  CLAHE          │       │
│  Enhancement    │       │
│  (clipLimit=2)  │       │
└─────────────────┘       │
│                         │
▼                         ▼
┌─────────────────────────────────┐
│  Stage 2: MobileNetV4 Classifier │
│  Binary: ICH vs No-ICH           │
│  Backbone: mnv4_conv_small       │
│  2.49M parameters                │
└─────────────────────────────────┘
│
▼
Hasil

## Dataset

- **Source**: RSNA Intracranial Hemorrhage Detection (Kaggle, 2019)
- **Total slices**: 752,803 DICOM images
- **Subset used**: 50,000 (25,000 positive + 25,000 negative)
- **Split**: 70% train / 15% val / 15% test (stratified)
- **Preprocessing**: Brain window (WL=40, WW=80), 224×224 resize

## Methodology

### Learning Curve Study
Mengikuti metodologi Cho et al. (2015) untuk medical image deep learning, kami melakukan studi *dataset size ablation* dengan 5 subset dengan 10k increments:
- 10,000 / 20,000 / 30,000 / 40,000 / 50,000 images

### Training Configuration
- **Optimizer**: AdamW (lr=1e-3, weight_decay=1e-4)
- **Scheduler**: CosineAnnealingLR + warm-up freeze (3 epoch)
- **Loss**: BCEWithLogitsLoss with class balancing
- **Batch size**: 64
- **Mixed precision**: Enabled (AMP)
- **Hardware**: NVIDIA RTX 4070 Laptop (8GB VRAM)

## Project Structure
synapse/
├── src/
│   ├── quality_gate.py    # tahap 1: blur & contrast detection
│   ├── clahe.py           # CLAHE preprocessing
│   ├── build_subset.py    # DICOM → PNG pipeline
│   ├── dataset.py         # PyTorch Dataset + augmentations
│   ├── model.py           # MobileNetV4 builder
│   ├── train.py           # Training loop
│   └── evaluate.py        # Test set evaluation
├── index.html             # Frontend (deployed to Rumahweb)
├── run_all_experiments.ps1
├── run_all_evaluations.ps1
└── extract_results.py

## 📈 Results

| Dataset Size | Best Val AUC | Best Epoch |
|---|---|---|
| 10,000 | 0.9221 | 23 |
| 20,000 | 0.9437 | 24 |
| 30,000 | 0.9505 | 16 |
| **40,000** | **0.9546** ⭐ | 22 |
| 50,000 | 0.9541 | 28 |

**Key findings**:
1. Performance plateau di 40,000 images (data saturation)
2. Model converges di epoch 16-28 epoch across all dataset sizes
3. hasil AUC sangat competitive with published RSNA single-model results (0.94-0.96)

## References

- Cho et al. (2015). *How much data is needed to train a medical image deep learning system?* arXiv:1511.06348
- Hestness et al. (2017). *Deep Learning Scaling is Predictable, Empirically.* arXiv:1712.00409
- Mishra et al. (2023). *Epoch and accuracy based empirical study.* PeerJ Computer Science

## Disclaimer

Sistem ini merupakan prototype PENELITIAN OPSI. Keputusan klinis harus melibatkan ahli medis yang terkualifikasi.

massive shoutout to claude lopyu so much
