"""Trainable linear head -- the only learned component of FroST.

The head is a multinomial logistic regression: a single Linear(2560 -> 8) layer
trained with a class-balanced cross-entropy loss (AdamW, weight decay, cosine
schedule). It is trained on GPU when one is available. The whole training set
is moved to the device once and minibatches are gathered with on-device index
permutations, which avoids a CPU data-loading bottleneck on the large
(~600k x 2560) feature matrix.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn

from . import config as C


def fit_predict_proba(X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray,
                      *, n_classes: int | None = None,
                      epochs: int = 150, lr: float = 3e-3, weight_decay: float = 1e-4,
                      batch_size: int = 16384, seed: int = 0,
                      device: str | None = None) -> np.ndarray:
    """Train the linear head and return class probabilities for X_eval.

    X_train / X_eval: (n, d) float feature matrices.
    y_train: (n,) int in [0, n_classes).
    n_classes: number of output classes (default C.N_CLASSES = 8). Used as 3 for
        the GPU position classifier in shl/transduction.py.
    Returns a (len(X_eval), n_classes) array of softmax probabilities.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n_classes = n_classes if n_classes is not None else C.N_CLASSES
    torch.manual_seed(seed)
    np.random.seed(seed)

    y_train = np.asarray(y_train).astype(np.int64)
    Xt = torch.from_numpy(np.ascontiguousarray(X_train, np.float32)).to(device)
    yt = torch.from_numpy(y_train).to(device)
    n, d = Xt.shape

    head = nn.Linear(d, n_classes).to(device)
    # Class-balanced cross-entropy: inverse-frequency weights, mean-normalized.
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    w = 1.0 / np.clip(counts, 1, None)
    w /= w.mean()
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(w, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    head.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss_fn(head(Xt[idx]), yt[idx]).backward()
            opt.step()
        sched.step()

    head.eval()
    Xe = torch.from_numpy(np.ascontiguousarray(X_eval, np.float32)).to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(Xe), 65536):
            out.append(torch.softmax(head(Xe[i:i + 65536]), dim=1).cpu().numpy())
    del Xt, yt, Xe
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out, axis=0)
