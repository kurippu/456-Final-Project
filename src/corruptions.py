"""Image perturbations used to stress-test the detector.

All functions take / return uint8 arrays of shape [N, H, W, 3] in 0..255 so the
corrupted image is exactly what would be saved to disk and re-loaded.

These are applied ONLY at test time. The model never sees them during training,
so the evaluation measures how well it copes with edits it was not prepared for
(as happens when an image is re-uploaded, resized or screenshotted online).
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def jpeg(images: np.ndarray, quality: int) -> np.ndarray:
    """Re-encode every image as JPEG at the given quality (1-95) and decode.

    Lower quality = coarser quantisation of the 8x8 DCT blocks, which removes
    fine high-frequency detail and adds blocky compression artefacts.
    """
    out = np.empty_like(images)
    for i, img in enumerate(images):
        # Save to an in-memory "file" instead of disk, then read it straight back.
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)  # rewind to the start of the buffer before reading
        out[i] = np.asarray(Image.open(buf).convert("RGB"))
    return out


def blur(images: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur with std `sigma` pixels (spatial axes only).

    sigma is given per axis as (batch, height, width, channel): 0 on the batch
    and channel axes means images and colour channels are not mixed together.
    mode="reflect" mirrors the image at its borders instead of padding with black.
    """
    x = images.astype(np.float32)  # filter in float to avoid rounding at each step
    x = gaussian_filter(x, sigma=(0, sigma, sigma, 0), mode="reflect")
    # Round back to valid 8-bit pixel values.
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def noise(images: np.ndarray, std: float, seed: int = 0) -> np.ndarray:
    """Additive i.i.d. Gaussian noise with std `std` on the 0-255 scale.

    A fixed seed makes the noisy test set identical on every run, so results
    are reproducible.
    """
    rng = np.random.default_rng(seed)
    x = images.astype(np.float32) + rng.normal(0.0, std, size=images.shape).astype(np.float32)
    # Clip because noise can push pixels below 0 or above 255.
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# Name -> function lookup so evaluation code can loop over corruption types.
CORRUPTIONS = {"jpeg": jpeg, "blur": blur, "noise": noise}

# Severity grids evaluated at test time (ordered mild -> severe).
SEVERITIES = {
    "jpeg": [95, 80, 60, 40, 20, 10],          # JPEG quality factor (lower = worse)
    "blur": [0.4, 0.6, 0.8, 1.0, 1.5, 2.0],    # Gaussian sigma (pixels)
    "noise": [2, 4, 8, 12, 16, 24],            # noise std (0-255 scale)
}
# The "representative" moderate setting used in confusion-matrix / ROC plots.
MODERATE = {"jpeg": 60, "blur": 1.0, "noise": 8}
# Human-readable names for axis labels and figure titles.
PARAM_LABEL = {"jpeg": "JPEG quality", "blur": "blur σ (px)", "noise": "noise σ (/255)"}
PRETTY = {"clean": "Clean", "jpeg": "JPEG", "blur": "Gaussian blur", "noise": "Gaussian noise"}


def apply(name: str, images: np.ndarray, level, seed: int = 0) -> np.ndarray:
    """Apply corruption `name` at strength `level` to a batch of images."""
    if name == "noise":
        return noise(images, level, seed=seed)  # only noise needs a random seed
    return CORRUPTIONS[name](images, level)
