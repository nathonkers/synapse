"""Pulls best validation AUC from each run's history.json and prints a clean table."""
import json
from pathlib import Path

tags = [
    "size10k_ep10",  "size10k_ep30",  "size10k_ep100",  "size10k_ep300",
    "size20k_ep10",  "size20k_ep30",  "size20k_ep100",  "size20k_ep300",
    "size30k_ep10",  "size30k_ep30",  "size30k_ep100",  "size30k_ep300",
    "size40k_ep10",  "size40k_ep30",  "size40k_ep100",  "size40k_ep300",
    "size50k_ep10",  "size50k_ep30",  "size50k_ep100",  "size50k_ep300",
]

print(f"\n{'Tag':<20} {'Best Val AUC':>15} {'Best Epoch':>15} {'Final Val AUC':>18}")
print("-" * 70)

for tag in tags:
    history_path = Path(f"results/{tag}/history.json")
    if not history_path.exists():
        print(f"{tag:<20} {'(no history file)':>15}")
        continue
    history = json.loads(history_path.read_text())
    if len(history) == 0:
        print(f"{tag:<20} {'(empty history)':>15}")
        continue
    best = max(history, key=lambda r: r["val_auc"])
    final = history[-1]
    print(f"{tag:<20} {best['val_auc']:>15.4f} {best['epoch']+1:>15d} {final['val_auc']:>18.4f}")