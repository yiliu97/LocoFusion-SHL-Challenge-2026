"""Raw SHL Challenge 2026 data loading.

Data is read directly from text files on every run -- there is no intermediate
.npy cache. The expected directory layout under DATA_DIR is described in
data/README.md:

  train/{Bag,Hips,Torso}/{Acc,Gyr,Mag}_{x,y,z}.txt + Label.txt   (whitespace-separated)
  validation/{Bag,Hips,Torso}/{Acc,Gyr,Mag}_{x,y,z}.txt + Label.txt
  test/{Acc,Gyr,Mag}_{x,y,z}.txt                                 (comma-separated, no labels)

Each line of a channel file is one 5-second frame of 500 samples. Labels in
Label.txt are 1..8 and are converted to 0..7 here. The only signal-level
operation is clipping the magnetometer channels to their training quantiles
(see compute_mag_clip / apply_mag_clip), which removes rare hardware spikes.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

from . import config as C


# ---------------------------------------------------------------------------
# Text-file readers
# ---------------------------------------------------------------------------

def _read_channel(path: Path, comma: bool) -> np.ndarray:
    """Read one channel file into a (n_frames, FRAME_LEN) float32 array.

    train / validation files are single-space separated; test files are
    comma-separated. The fast pandas C parser is used, with a dependency-free
    line-by-line fallback.
    """
    if not path.exists():
        raise FileNotFoundError(f"missing channel file: {path}")
    delimiter = "," if comma else " "
    try:
        import pandas as pd
        arr = pd.read_csv(path, header=None, sep=delimiter, dtype=np.float32,
                          engine="c", na_filter=False).to_numpy(np.float32)
    except Exception:
        # Fallback: line-by-line parsing (slower but dependency-free).
        rows = []
        with open(path, "r") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(np.fromstring(line, sep=delimiter))
        arr = np.asarray(rows, dtype=np.float32)
    # Tolerate a trailing empty column produced by a trailing delimiter.
    if arr.shape[1] == C.FRAME_LEN + 1:
        arr = arr[:, :C.FRAME_LEN]
    if arr.shape[1] != C.FRAME_LEN:
        raise ValueError(f"{path}: expected {C.FRAME_LEN} columns, got {arr.shape[1]}")
    return arr


def _read_labels(path: Path) -> np.ndarray:
    """Read Label.txt into frame-level labels 0..7 (per-frame majority vote)."""
    if not path.exists():
        raise FileNotFoundError(f"missing label file: {path}")
    out = []
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            vals = np.fromstring(line, sep=" ", dtype=np.int64)
            if vals.size == 0:
                vals = np.fromstring(line, sep=",", dtype=np.int64)
            uniq, cnt = np.unique(vals, return_counts=True)
            out.append(int(uniq[np.argmax(cnt)]))
    y = np.asarray(out, dtype=np.int64) - 1  # 1..8 -> 0..7
    if y.min() < 0 or y.max() >= C.N_CLASSES:
        raise ValueError(f"{path}: labels out of range after shift to 0..{C.N_CLASSES - 1}")
    return y.astype(np.int8)


# ---------------------------------------------------------------------------
# Split loading
# ---------------------------------------------------------------------------

def load_split(split: str):
    """Load one split into (X, y).

    split in {"train", "validation", "test"}. X is float16 of shape
    (n_frames, FRAME_LEN, 9) in the channel order of config.CHANNELS, with the
    three body positions concatenated position-major (Bag, Hips, Torso). y is
    int8 of shape (n_frames,) for train/validation, or None for test.
    """
    if split not in ("train", "validation", "test"):
        raise ValueError(f"unknown split: {split}")
    comma = split == "test"

    if split == "test":
        base = C.DATA_DIR / "test"
        chans = [_read_channel(base / f"{ch}.txt", comma) for ch in C.CHANNELS]
        X = np.stack(chans, axis=-1).astype(np.float16)
        return X, None

    X_parts, y_parts = [], []
    for pos in C.POSITIONS:
        base = C.DATA_DIR / split / pos
        chans = [_read_channel(base / f"{ch}.txt", comma) for ch in C.CHANNELS]
        X_parts.append(np.stack(chans, axis=-1).astype(np.float16))
        y_parts.append(_read_labels(base / "Label.txt"))
    return np.concatenate(X_parts, axis=0), np.concatenate(y_parts, axis=0)


# ---------------------------------------------------------------------------
# Magnetometer spike clipping
# ---------------------------------------------------------------------------

def compute_mag_clip(X_train: np.ndarray) -> dict:
    """Estimate per-channel clip bounds for the magnetometer channels.

    Bounds are the CLIP_QUANTILES quantiles measured on a fixed 60k-frame sample
    of the Bag and Torso training positions, matching the experimental setup
    that produced the reported numbers. Returns {channel_index: (lo, hi)}.
    """
    rng = np.random.default_rng(0)
    n = C.N_TRAIN_PER_POS
    rows = np.sort(rng.choice(n, size=min(60000, n), replace=False))
    bag = X_train[:n]                     # Bag block
    torso = X_train[2 * n:3 * n]          # Torso block (position-major order)
    clip = {}
    for ci, ch in enumerate(C.CHANNELS):
        if ch not in C.MAG_CHANNELS:
            continue
        v = np.concatenate([bag[rows, :, ci].reshape(-1).astype(np.float32),
                            torso[rows, :, ci].reshape(-1).astype(np.float32)])
        lo, hi = np.quantile(v, C.CLIP_QUANTILES)
        clip[ci] = (float(lo), float(hi))
    return clip


def apply_mag_clip(X: np.ndarray, clip: dict) -> np.ndarray:
    """Clip the magnetometer channels of X in place using bounds from compute_mag_clip."""
    for ci, (lo, hi) in clip.items():
        np.clip(X[:, :, ci], lo, hi, out=X[:, :, ci])
    return X
