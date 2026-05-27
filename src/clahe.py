"""
CLAHE (Contrast Limited Adaptive Histogram Equalization) for CT brain scans.

CLAHE divides the image into small tiles, equalizes the histogram of each tile
independently, then blends them together. The "clip limit" prevents over-
amplification of noise.

Recommended parameters for CT brain windows (from medical imaging literature):
  - clipLimit = 2.0
  - tileGridSize = (8, 8)
"""

import cv2
import numpy as np

# Parameters justified in the research literature
CLIP_LIMIT = 2.0
TILE_GRID_SIZE = (8, 8)

# Create CLAHE object once and reuse it (faster than recreating every call)
_clahe = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILE_GRID_SIZE)


def apply_clahe(image):
    """Apply CLAHE to a grayscale uint8 image. Returns the enhanced image."""
    if image.dtype != np.uint8:
        raise ValueError(
            f"CLAHE expects uint8 image, got {image.dtype}. "
            "Convert your image to 0-255 range first."
        )
    if image.ndim == 3:
        # If 3-channel, apply CLAHE to each channel separately
        return np.stack(
            [_clahe.apply(image[..., c]) for c in range(image.shape[2])],
            axis=-1,
        )
    return _clahe.apply(image)


def enhance_if_needed(image):
    """
    Run the full Stage 1 pipeline:
      1. Check image quality
      2. If low quality, apply CLAHE
      3. If good quality, return unchanged

    Returns: (enhanced_image, was_clahe_applied)
    """
    from quality_gate import is_low_quality
    if is_low_quality(image):
        return apply_clahe(image), True
    return image, False


# ---------- Self-test with realistic foggy image ----------
if __name__ == "__main__":
    from quality_gate import quality_metrics

    print("Running CLAHE self-test...\n")

    # Build a realistic CT-like image with full brightness range
    img = np.zeros((224, 224), dtype=np.uint8)
    cv2.circle(img, (112, 112), 95, 220, -1)   # bright skull
    cv2.circle(img, (112, 112), 88, 80, -1)    # dark brain interior
    cv2.circle(img, (140, 100), 18, 160, -1)   # bleed (medium bright)
    cv2.circle(img, (90, 130), 12, 140, -1)    # second small bleed
    # Add some texture
    noise = np.random.randint(-15, 15, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Now FOG it heavily: compress range AND add gray haze (simulates
    # what a low-quality scan looks like)
    foggy = (img.astype(np.float32) * 0.35 + 110).astype(np.uint8)

    # Measure before
    before = quality_metrics(foggy)
    print(f"BEFORE CLAHE:  blur={before['blur']:7.1f}  contrast={before['contrast']:5.1f}")

    # Apply CLAHE
    enhanced = apply_clahe(foggy)

    # Measure after
    after = quality_metrics(enhanced)
    print(f"AFTER CLAHE:   blur={after['blur']:7.1f}  contrast={after['contrast']:5.1f}")

    print(f"\nContrast improved by {after['contrast'] / before['contrast']:.1f}x")

    # Save side-by-side: [original sharp] [foggy] [CLAHE-enhanced]
    side_by_side = np.hstack([img, foggy, enhanced])
    output_path = "results/clahe_test.png"
    cv2.imwrite(output_path, side_by_side)
    print(f"\nSaved comparison to: {output_path}")
    print("Three panels: [original] [foggy/degraded] [CLAHE recovered]")