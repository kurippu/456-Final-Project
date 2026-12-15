"""CIFAKE data loading.

The Kaggle archive contains 120k 32x32 JPEGs laid out as
    train/{REAL,FAKE}/*.jpg   (50k + 50k)
    test/{REAL,FAKE}/*.jpg    (10k + 10k)

Images are decoded once straight from the zip (no extraction: 120k tiny files
waste a lot of disk) and cached as uint8 arrays in data/cifake_<split>.npz.

Label convention used everywhere in this project:
    0 = REAL photograph (CIFAR-10)
    1 = FAKE / AI-generated (Stable Diffusion v1.4)  <- the "positive" class
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# ---- paths -------------------------------------------------------------------
# ROOT is the project folder (this file lives in ROOT/src/).
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ZIP_PATH = DATA_DIR / "raw" / "cifake.zip"
# Public Kaggle download endpoint for the dataset (works without an API key).
KAGGLE_URL = ("https://www.kaggle.com/api/v1/datasets/download/"
              "birdy654/cifake-real-and-ai-generated-synthetic-images")

# ---- labels ------------------------------------------------------------------
CLASS_NAMES = ["REAL", "FAKE"]   # index -> name (used for plot labels)
LABELS = {"REAL": 0, "FAKE": 1}  # folder name -> integer label

# ImageNet per-channel mean / std. The pretrained ResNet-18 was trained on
# inputs normalised this way, so we normalise CIFAKE the same way.
# Shape (1, 3, 1, 1) so it broadcasts over a batch of NCHW images.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def download(zip_path: Path = ZIP_PATH) -> Path:
    """Download the CIFAKE zip from Kaggle if it is not already on disk."""
    if zip_path.exists():
        return zip_path
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading CIFAKE from Kaggle -> {zip_path}")
    urllib.request.urlretrieve(KAGGLE_URL, zip_path)
    return zip_path


def _decode_split(zf: zipfile.ZipFile, split: str):
    """Decode every image of one split ("train" or "test") from the open zip.

    Returns images as a uint8 array [N, 32, 32, 3], integer labels [N] and the
    original file names [N] (useful for tracing an example back to its file).
    """
    # All image files under e.g. "train/", sorted so the order is deterministic.
    names = sorted(n for n in zf.namelist()
                   if n.startswith(f"{split}/") and n.lower().endswith((".jpg", ".png")))
    # Pre-allocate the output arrays instead of growing Python lists (faster,
    # and avoids a large temporary copy at the end).
    images = np.empty((len(names), 32, 32, 3), dtype=np.uint8)
    labels = np.empty(len(names), dtype=np.int64)
    for i, name in enumerate(names):
        # Read the compressed bytes from the zip and decode them in memory.
        with Image.open(io.BytesIO(zf.read(name))) as im:
            images[i] = np.asarray(im.convert("RGB"))
        # The class is the folder name: "train/FAKE/123.jpg" -> "FAKE" -> 1.
        labels[i] = LABELS[name.split("/")[1]]
    return images, labels, np.array(names)


def load_split(split: str, zip_path: Path = ZIP_PATH):
    """Return (images uint8 [N,32,32,3], labels int64 [N], file names [N]).

    The first call decodes the JPEGs (~10 s) and saves an .npz cache; later
    calls just load the cache.
    """
    cache = DATA_DIR / f"cifake_{split}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["images"], d["labels"], d["names"]
    with zipfile.ZipFile(download(zip_path)) as zf:
        print(f"Decoding {split} split from zip (one-time)...")
        images, labels, names = _decode_split(zf, split)
    np.savez(cache, images=images, labels=labels, names=names)
    return images, labels, names


def train_val_split(labels: np.ndarray, val_frac: float = 0.1, seed: int = 0):
    """Stratified split of indices into train / validation.

    "Stratified" = each class is split separately, so the validation set keeps
    the same 50/50 REAL/FAKE balance as the training set. The official test
    split is never touched during training; validation comes out of train/.
    """
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in np.unique(labels):
        # Shuffle the indices of this class, then take the first val_frac of them.
        idx = rng.permutation(np.flatnonzero(labels == c))
        n_val = int(round(len(idx) * val_frac))
        va.append(idx[:n_val])
        tr.append(idx[n_val:])
    return np.concatenate(tr), np.concatenate(va)


def to_tensor(images_uint8: np.ndarray) -> torch.Tensor:
    """uint8 NHWC numpy -> uint8 NCHW torch (normalisation happens on device).

    Images stay uint8 (1 byte/pixel) until they reach the GPU, which keeps the
    whole 100k-image training set at ~300 MB in RAM instead of ~1.2 GB as float32.
    """
    return torch.from_numpy(images_uint8).permute(0, 3, 1, 2).contiguous()


def normalize(x_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 [0,255] -> float in [0,1] -> ImageNet-normalised float."""
    x = x_uint8.float().div_(255.0)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def batches(x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool,
            generator: torch.Generator | None = None):
    """Minimal in-memory loader: the whole dataset (~300 MB uint8) fits in RAM,
    so a DataLoader with worker processes would only add overhead.

    Yields (images, labels) mini-batches; the last batch may be smaller.
    """
    n = len(x)
    # A fresh random order every epoch when shuffling; fixed order otherwise.
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for s in range(0, n, batch_size):
        idx = order[s:s + batch_size]
        yield x[idx], y[idx]
