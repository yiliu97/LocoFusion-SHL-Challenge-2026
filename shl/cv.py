"""Time-block cross-validation folds.

SHL frames are consecutive in time and neighbouring frames are strongly
autocorrelated, so a random fold split would leak near-duplicate local context
between training and evaluation. Instead, each position's time line is cut into
contiguous blocks and whole blocks are assigned to folds. The pooled
out-of-fold prediction over these blocks is the leaderboard proxy used for the
L1 protocol.
"""
from __future__ import annotations
import numpy as np


def make_blocks(n_frames: int, n_blocks: int) -> list[tuple[int, int]]:
    """Cut [0, n_frames) into n_blocks contiguous [start, end) intervals."""
    edges = np.linspace(0, n_frames, num=n_blocks + 1, dtype=int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(n_blocks)]


def segmented_fold_ids(segment_lengths: list[int], n_folds: int = 5,
                       n_blocks_per_seg: int = 20, seed: int = 0) -> np.ndarray:
    """Assign time-block fold ids for a sequence of independent segments.

    Each segment (one position's contiguous time line) is cut into
    n_blocks_per_seg contiguous blocks; blocks are assigned to folds in a
    round-robin order so every fold spans the whole time line evenly. Returns a
    fold-id array of length sum(segment_lengths), segments concatenated in order.
    """
    out = []
    counter = 0
    rng = np.random.default_rng(seed)
    for length in segment_lengths:
        blocks = make_blocks(length, n_blocks_per_seg)
        order = rng.permutation(n_blocks_per_seg)
        seg = np.empty(length, dtype=np.int64)
        for b in order:
            start, end = blocks[b]
            seg[start:end] = counter % n_folds
            counter += 1
        out.append(seg)
    return np.concatenate(out)
