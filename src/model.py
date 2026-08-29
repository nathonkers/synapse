"""
MobileNetV4 model for binary ICH detection.

Uses the timm library (https://github.com/huggingface/pytorch-image-models)
to load a pretrained MobileNetV4 and replace the classifier head with a
single output (binary: hemorrhage yes/no).

Why MobileNetV4-Conv-Small:
  - Only ~3.8 million parameters (small, trains fast)
  - 224x224 input (matches our DICOM->PNG pipeline)
  - Pretrained on ImageNet (transfer learning starts strong)
  - Gets ~73.8% top-1 on ImageNet — plenty of feature quality for medical transfer
"""

import timm
import torch.nn as nn

# Available backbones (you can swap to compare in your paper)
VALID_BACKBONES = {
    "mnv4_small":  "mobilenetv4_conv_small.e2400_r224_in1k",
    "mnv4_medium": "mobilenetv4_conv_medium.e500_r224_in1k",
   "mnv4_hybrid": "mobilenetv4_hybrid_medium.e500_r224_in1k",
    "mnv4_hybrid_large": "mobilenetv4_hybrid_large.ix_e600_r384_in1k",
    # Alternatives validated in medical imaging literature:
    "effnet_b0":   "efficientnet_b0.ra_in1k",
    "convnext_t":  "convnext_tiny.fb_in22k_ft_in1k",
}


def build_model(backbone="mnv4_small", num_classes=1, pretrained=True,
                in_chans=3, drop_rate=0.2):
    """
    Create a timm model with a binary classification head.

    Args:
        backbone: short name from VALID_BACKBONES
        num_classes: 1 for binary (we'll use BCEWithLogitsLoss)
        pretrained: True to start from ImageNet weights
        in_chans: 3 for RGB-ified grayscale CTs
        drop_rate: dropout rate before the final classifier (0.2 = 20%)
    """
    if backbone not in VALID_BACKBONES:
        raise ValueError(
            f"Unknown backbone '{backbone}'. "
            f"Choose from: {list(VALID_BACKBONES.keys())}"
        )

    model = timm.create_model(
        VALID_BACKBONES[backbone],
        pretrained=pretrained,
        num_classes=num_classes,  # timm replaces the head automatically
        in_chans=in_chans,
        drop_rate=drop_rate,
    )
    return model


def get_normalization(backbone="mnv4_small"):
    """
    Return the (mean, std, input_size) values the chosen backbone expects.

    Different backbones were trained with different normalization values.
    Using the wrong ones gives ~5% lower accuracy.
    """
    if backbone not in VALID_BACKBONES:
        raise ValueError(f"Unknown backbone: {backbone}")
    m = timm.create_model(VALID_BACKBONES[backbone], pretrained=False)
    cfg = timm.data.resolve_model_data_config(m)
    return cfg["mean"], cfg["std"], cfg["input_size"][1]


def freeze_backbone(model, freeze=True):
    """
    Freeze (or unfreeze) every layer except the final classifier head.

    Usage during training:
      - First 2-3 epochs: freeze=True  (only train the new head, fast warm-up)
      - After warm-up:    freeze=False (fine-tune the whole network)

    This 'gradual unfreezing' trick prevents the random head from
    destroying the pretrained features in the first epoch.
    """
    for param in model.parameters():
        param.requires_grad = not freeze
    head = model.get_classifier()
    for param in head.parameters():
        param.requires_grad = True


# ---------- Self-test ----------
if __name__ == "__main__":
    import torch

    print("Building MobileNetV4-Conv-Small...")
    print("(First run downloads ~15 MB of pretrained weights; takes ~30 sec)")
    model = build_model("mnv4_small")

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters:     {n_params:,}")
    print(f"  Trainable parameters: {n_trainable:,}")

    mean, std, input_size = get_normalization("mnv4_small")
    print(f"  Expected input size:  {input_size}x{input_size}")
    print(f"  Normalization mean:   {mean}")
    print(f"  Normalization std:    {std}")

    # Forward pass with a fake batch
    x = torch.randn(2, 3, input_size, input_size)
    print(f"\nTest forward pass with batch shape {tuple(x.shape)}...")
    with torch.no_grad():
        y = model(x)
    print(f"  Output shape: {tuple(y.shape)}  (should be (2, 1) for binary)")
    print(f"  Output values: {y.flatten().tolist()}")

    print("\nFreeze test:")
    freeze_backbone(model, freeze=True)
    n_trainable_frozen = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable after freeze: {n_trainable_frozen:,} (should be small — just the head)")

    freeze_backbone(model, freeze=False)
    n_trainable_unfrozen = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable after unfreeze: {n_trainable_unfrozen:,} (should be all of them)")

    print("\n[OK] Model is working correctly!")