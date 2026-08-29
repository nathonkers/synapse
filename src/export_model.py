"""Ekstrak bobot model dari checkpoint training untuk deploy (buang optimizer dll)."""
import torch
from pathlib import Path

CKPT = "checkpoints/hybrid_large_384_reg/hybrid_large_384_reg_best.pt"
OUT = "deploy_model/synapse_model.pt"

Path("deploy_model").mkdir(exist_ok=True)

ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
# Simpan HANYA state_dict model (bobotnya saja)
torch.save(ckpt["model"], OUT)

import os
orig_mb = os.path.getsize(CKPT) / 1e6
new_mb = os.path.getsize(OUT) / 1e6
print(f"Checkpoint asli: {orig_mb:.0f} MB")
print(f"Model deploy:    {new_mb:.0f} MB")
print(f"Tersimpan di:    {OUT}")
print(f"Epoch terbaik:   {ckpt.get('epoch', '?')}, val AUC: {ckpt.get('best_auc', 0):.4f}")