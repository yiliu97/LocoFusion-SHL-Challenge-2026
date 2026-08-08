"""Paths and dataset constants.

All paths are relative to the repository root and resolved with pathlib, so the
code runs unchanged on Linux, Windows, and macOS. Two environment variables can
override the defaults:
  SHL_DATA_DIR     -- dataset directory (default: code/data)
  SHL_RESULTS_DIR  -- results directory (default: code/results)
"""
from __future__ import annotations
import os
from pathlib import Path

# This file is code/shl/config.py -- parents[1] is the repository root code/.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("SHL_DATA_DIR", REPO_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("SHL_RESULTS_DIR", REPO_ROOT / "results"))

# ---- Dataset specification (SHL Challenge 2026) ----
FRAME_LEN = 500                       # 500 samples per frame = 5 s at 100 Hz
CHANNELS = ["Acc_x", "Acc_y", "Acc_z",
            "Gyr_x", "Gyr_y", "Gyr_z",
            "Mag_x", "Mag_y", "Mag_z"]
N_CHANNELS = len(CHANNELS)
MAG_CHANNELS = ["Mag_x", "Mag_y", "Mag_z"]   # magnetometer channels (spike-clipped)
CLIP_QUANTILES = (0.005, 0.995)              # quantile range for magnetometer clipping
N_CLASSES = 8
CLASS_NAMES = ["Still", "Walk", "Run", "Bike", "Car", "Bus", "Train", "Subway"]

# The test set contains only the Bag / Hips / Torso body positions (no Hand);
# train and validation are restricted to the same three positions for alignment.
POSITIONS = ["Bag", "Hips", "Torso"]
N_TRAIN_PER_POS = 196072              # train (User 1) frames per position
N_VAL_PER_POS = 28789                 # validation (Users 2/3) frames per position
N_TEST = 92726                        # test frames

# ---- Frozen foundation model ----
HF_CHECKPOINT = "paris-noah/MantisV2"  # MantisV2 weights, downloaded from the Hugging Face Hub
