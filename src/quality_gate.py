"""
Quality gate for CT brain scans.

Decides whether an image is "good quality" (skip CLAHE)
or "low quality" (needs CLAHE enhancement first).

Two metrics:
  1. Variance of Laplacian -> measures sharpness (low = blurry)
  2. Standard deviation    -> measures contrast  (low = foggy)

If EITHER is below threshold, the image is flagged as low quality.
"""

import cv2
import numpy as np

# Starting thresholds (we'll tune these later on real CT scans)
BLUR_THRESHOLD = 80.0      # below this = blurry
CONTRAST_THRESHOLD = 25.0  # below this = foggy / low contrast


def quality_metrics(image):
    """Compute blur and contrast scores for a grayscale image."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.Laplacian(image, cv2.CV_64F).var()
    contrast = float(image.std())
    return {"blur": float(blur), "contrast": contrast}


def is_low_quality(image, blur_thresh=BLUR_THRESHOLD, contrast_thresh=CONTRAST_THRESHOLD):
    """Return True if the image needs CLAHE enhancement."""
    m = quality_metrics(image)
    return m["blur"] < blur_thresh or m["contrast"] < contrast_thresh


# ---------- Self-test: run this file directly to see it work ----------
if __name__ == "__main__":
    print("Running quality gate self-test...\n")

    # Test 1: a sharp, high-contrast synthetic image
    sharp = np.zeros((224, 224), dtype=np.uint8)
    cv2.rectangle(sharp, (50, 50), (174, 174), 255, -1)
    cv2.circle(sharp, (112, 112), 30, 0, -1)
    m1 = quality_metrics(sharp)
    print(f"SHARP image:  blur={m1['blur']:7.1f}  contrast={m1['contrast']:5.1f}  "
          f"-> low_quality={is_low_quality(sharp)}")

    # Test 2: a blurry version of the same image
    blurry = cv2.GaussianBlur(sharp, (31, 31), 10)
    m2 = quality_metrics(blurry)
    print(f"BLURRY image: blur={m2['blur']:7.1f}  contrast={m2['contrast']:5.1f}  "
          f"-> low_quality={is_low_quality(blurry)}")

    # Test 3: a foggy / low-contrast image
    foggy = np.full((224, 224), 128, dtype=np.uint8)
    foggy = foggy + np.random.randint(-10, 10, foggy.shape, dtype=np.int16)
    foggy = np.clip(foggy, 0, 255).astype(np.uint8)
    m3 = quality_metrics(foggy)
    print(f"FOGGY image:  blur={m3['blur']:7.1f}  contrast={m3['contrast']:5.1f}  "
          f"-> low_quality={is_low_quality(foggy)}")

    print("\nIf the SHARP image says low_quality=False and the other two say True,")
    print("the quality gate is working correctly.")