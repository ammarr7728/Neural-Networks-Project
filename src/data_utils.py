"""Data loading for the Chest X-Ray Pneumonia project.

Label convention: 0 = NORMAL, 1 = PNEUMONIA.
Images are center-cropped to a square and then resized (v3). The v2 cache squashed
non-square images to a square, which distorted the aspect ratio (a class-correlated cue).
The official TEST split is kept held out. Official TRAIN + VALIDATION are
combined and re-split stratified into train/validation because the HF
validation split contains only 16 images.

Exact duplicates are handled before the new split. If an image occurs in the
official test set, its copies are removed from the train/validation pool.
The official test examples themselves are retained unchanged.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

HF_ID = "hf-vision/chest-xray-pneumonia"
IMG_SIZE = 128
SEED = 42
CACHE_VERSION = 3
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
ROOT = Path(__file__).resolve().parents[1]
# Versioned cache prevents accidentally reusing an older cache (v2 = squashed, not cropped).
CACHE_PATH = ROOT / "data" / "cache" / f"xray_{IMG_SIZE}_official_test_v3_centercrop.npz"


def center_square(im):
    """Center-crop a PIL image to a square (no aspect-ratio distortion)."""
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return im.crop((left, top, left + s, top + s))


def preprocess_image(im, img_size: int = IMG_SIZE) -> np.ndarray:
    """PIL image (any mode/size) -> (img_size, img_size) uint8 grayscale.

    Single source of truth for image preprocessing: used by build_cache() for training
    data and must be reused by predict.py so training and inference cannot diverge.
    """
    im = im.convert("L")
    return np.asarray(center_square(im).resize((img_size, img_size)), dtype=np.uint8)


def _label_names(split) -> list[str]:
    names = split.features["label"].names
    normalized = [str(n).upper() for n in names]
    if normalized != CLASS_NAMES:
        raise ValueError(f"Unexpected label names/order: {names}; expected {CLASS_NAMES}")
    return normalized


def build_cache(path: Path = CACHE_PATH, img_size: int = IMG_SIZE, seed: int = SEED) -> Path:
    """Download, preprocess and cache a leakage-aware train/val/test split.

    Official test is never merged into the training pool. Official train and
    validation are combined, de-duplicated, then split 85/15 stratified.
    """
    from datasets import load_dataset

    ds = load_dataset(HF_ID)
    required = {"train", "validation", "test"}
    # Some dataset revisions name the validation split 'val'.
    val_name = "validation" if "validation" in ds else "val" if "val" in ds else None
    if "train" not in ds or "test" not in ds or val_name is None:
        raise ValueError(f"Expected train/validation/test splits; found {list(ds.keys())}")

    def collect(split_name: str):
        split = ds[split_name]
        _label_names(split)
        images, labels, hashes, widths, heights = [], [], [], [], []
        for ex in split:
            im = ex["image"].convert("L")
            w, h = im.size
            pixels = np.asarray(im, dtype=np.uint8)
            digest = hashlib.sha256(f"{w}x{h}".encode() + pixels.tobytes()).hexdigest()
            resized = preprocess_image(im, img_size)
            images.append(resized)
            labels.append(int(ex["label"]))
            hashes.append(digest)
            widths.append(w)
            heights.append(h)
        if not images:
            raise ValueError(f"Split {split_name!r} is empty")
        return {
            "X": np.stack(images), "y": np.asarray(labels, dtype=np.int64),
            "hash": hashes, "w": np.asarray(widths), "h": np.asarray(heights),
        }

    train = collect("train")
    val = collect(val_name)
    test = collect("test")
    n_raw = len(train["y"]) + len(val["y"]) + len(test["y"])

    # Preserve every official test row. Remove any matching train/val image so
    # an exact copy cannot leak from training into evaluation.
    test_hashes = set(test["hash"])
    pool = []
    seen_pool = set()
    removed_test_copies = 0
    removed_pool_duplicates = 0
    for split_name, part in (("train", train), (val_name, val)):
        for i, digest in enumerate(part["hash"]):
            if digest in test_hashes:
                removed_test_copies += 1
                continue
            if digest in seen_pool:
                removed_pool_duplicates += 1
                continue
            seen_pool.add(digest)
            pool.append((part, i, split_name))

    if not pool:
        raise ValueError("No train/validation images remain after duplicate filtering")

    X_pool = np.stack([p["X"][i] for p, i, _ in pool])
    y_pool = np.asarray([p["y"][i] for p, i, _ in pool], dtype=np.int64)
    origin_pool = np.asarray([s for _, _, s in pool])
    w_pool = np.asarray([p["w"][i] for p, i, _ in pool])
    h_pool = np.asarray([p["h"][i] for p, i, _ in pool])

    indices = np.arange(len(y_pool))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.15, stratify=y_pool, random_state=seed
    )

    X = np.concatenate([X_pool[train_idx], X_pool[val_idx], test["X"]], axis=0)
    y = np.concatenate([y_pool[train_idx], y_pool[val_idx], test["y"]], axis=0)
    split_codes = np.concatenate([
        np.zeros(len(train_idx), dtype=np.int8),
        np.ones(len(val_idx), dtype=np.int8),
        np.full(len(test["y"]), 2, dtype=np.int8),
    ])
    origin = np.concatenate([origin_pool[train_idx], origin_pool[val_idx],
                             np.full(len(test["y"]), "test")])
    orig_w = np.concatenate([w_pool[train_idx], w_pool[val_idx], test["w"]])
    orig_h = np.concatenate([h_pool[train_idx], h_pool[val_idx], test["h"]])

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, X=X, y=y, split=split_codes, n_raw=np.asarray(n_raw),
        origin=origin, orig_w=orig_w, orig_h=orig_h,
        removed_test_copies=np.asarray(removed_test_copies),
        removed_pool_duplicates=np.asarray(removed_pool_duplicates),
        cache_version=np.asarray(CACHE_VERSION), seed=np.asarray(seed), img_size=np.asarray(img_size),
    )
    return path


def load_all(path: Path = CACHE_PATH, rebuild: bool = False) -> dict:
    """Load cached arrays; build them on first use or when rebuild=True."""
    path = Path(path)
    if rebuild or not path.exists():
        build_cache(path)
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    if int(data.get("cache_version", np.asarray(0))) != CACHE_VERSION:
        raise ValueError("Outdated data cache. Delete it and rebuild with the current data_utils.py")
    return data


def load_splits(path: Path = CACHE_PATH) -> dict:
    """Return train/val/test arrays (uint8 images, pixel range 0..255)."""
    d = load_all(path)
    out = {}
    for code, name in enumerate(("train", "val", "test")):
        mask = d["split"] == code
        out[f"X_{name}"] = d["X"][mask]
        out[f"y_{name}"] = d["y"][mask]
    return out


def downsample(X: np.ndarray, factor: int) -> np.ndarray:
    """Average-pool (N,H,W) images by an integer factor."""
    n, h, w = X.shape
    if factor < 1 or h % factor or w % factor:
        raise ValueError(f"factor={factor} must divide image dimensions {(h, w)}")
    return X.reshape(n, h // factor, factor, w // factor, factor).mean(axis=(2, 4))
