"""Frozen MantisV2 multi-scale self-ensemble feature extractor (GPU-optimized).

FroST encodes each 5-second, 9-channel IMU window with a frozen MantisV2
raw-IMU time-series foundation model (downloaded from the Hugging Face Hub).
The encoder is never updated. Following the MantisV2 test-time methodology, we

  * read an intermediate (layer-2) representation rather than the final layer;
  * apply the encoder to each of the 9 channels (channels are stacked into the
    batch dim so MantisV2 is called once per batch instead of nine times);
  * build a self-ensemble over five input views -- the window resampled to
    scales {128, 256, 512, 1024} plus a first-difference branch at scale 512.

Each of the five views is L2-normalized and reduced to 512 dimensions with PCA,
and the five 512-d blocks are concatenated into a single 2560-d feature. The
PCA and scaler of every block are fit on the training (source) features only
and then applied unchanged to validation and test features. Standardization,
L2 normalization, and PCA all run on the GPU (covariance + eigh on the small
d x d matrix), so the only host-device transfer per view is the final
projected feature.
"""
from __future__ import annotations
import time
import numpy as np
import torch
import torch.nn.functional as F

from . import config as C

# Five self-ensemble views: (resample length, first-difference flag).
SCALES = [(512, False), (128, False), (256, False), (1024, False), (512, True)]
PCA_DIM = 512          # per-view dimensionality after PCA (5 x 512 = 2560)
LAYER = 2              # intermediate transformer layer read from the encoder
TOKEN = "combined"     # output-token aggregation (CLS concatenated with mean)

# Per-window external batch size. Internally each batch produces B * 9 MantisV2
# inputs (one per channel), so the effective forward batch is 9x this value.
DEFAULT_BATCH = 96


def _sanitize_gpu(Z: torch.Tensor) -> torch.Tensor:
    """Zero out any non-finite rows in place, on the current device."""
    finite = torch.isfinite(Z).all(dim=1)
    n_bad = int((~finite).sum().item())
    if n_bad:
        print(f"    [sanitize] zeroed {n_bad} non-finite rows", flush=True)
        Z[~finite] = 0.0
    return Z


def _l2_normalize_(Z: torch.Tensor) -> torch.Tensor:
    """Row-wise L2 normalize, in place."""
    Z.div_(Z.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12))
    return Z


def _fit_block_gpu(Z: torch.Tensor, pca_dim: int):
    """Fit per-view StandardScaler + L2 normalization + PCA on Z (in place).

    Z: (n, d) float32 tensor on the active device. The tensor is mutated
    (standardized, L2-normalized, then PCA-centered) and the projected
    (n, pca_dim) result is returned together with the fitted block that can be
    reused by _apply_block_gpu to transform other splits.
    """
    mean = Z.mean(dim=0)
    std = Z.std(dim=0).clamp_min(1e-8)
    Z.sub_(mean).div_(std)
    _l2_normalize_(Z)
    pca_mean = None
    pc = None
    if Z.shape[1] > pca_dim:
        pca_mean = Z.mean(dim=0)
        Z.sub_(pca_mean)
        # Covariance matrix is d x d (small); eigh gives ascending eigenvalues.
        cov = (Z.T @ Z) / (Z.shape[0] - 1)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        pc = eigvecs[:, -pca_dim:].flip(1).contiguous()           # (d, pca_dim)
        Z_proj = Z @ pc
    else:
        Z_proj = Z
    return (mean, std, pca_mean, pc), Z_proj


def _apply_block_gpu(Z: torch.Tensor, block) -> torch.Tensor:
    """Apply a fitted (StandardScaler + L2 + PCA) block to Z on the GPU, in place."""
    mean, std, pca_mean, pc = block
    Z.sub_(mean).div_(std)
    _l2_normalize_(Z)
    if pc is not None:
        Z.sub_(pca_mean)
        Z = Z @ pc
    return Z


class MantisSelfEnsemble:
    """Loads frozen MantisV2 once and produces the 2560-d self-ensemble feature.

    Typical use:
        se = MantisSelfEnsemble()
        F_train, (F_val,) = se.fit_transform(X_train, [X_val])  # fits PCA on X_train
        F_test = se.transform(X_test)                           # reuses fitted PCA
    """

    def __init__(self, device: str | None = None, batch: int = DEFAULT_BATCH):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch = batch
        print(f"[mantis] loading frozen MantisV2 from {C.HF_CHECKPOINT} "
              f"(device={self.device}, batch={self.batch})", flush=True)
        self.net = self._load()
        self._blocks: list | None = None

    def _load(self):
        from mantis.architecture import MantisV2
        net = MantisV2(return_transf_layer=LAYER, output_token=TOKEN,
                       device=self.device).from_pretrained(C.HF_CHECKPOINT)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        return net

    @torch.no_grad()
    def _extract(self, X: np.ndarray, scale: int, diff: bool) -> torch.Tensor:
        """Encode every window in X under one self-ensemble view (GPU resident).

        X: (M, FRAME_LEN, 9). Returns a (M, 9 * token_dim) float32 tensor still
        on self.device. The 9 channels of each batch are stacked into the batch
        dimension so MantisV2 is called once per chunk instead of nine times.
        """
        parts: list[torch.Tensor] = []
        n = len(X)
        for i in range(0, n, self.batch):
            xb = np.asarray(X[i:i + self.batch], dtype=np.float32)        # (B, 500, 9)
            B = xb.shape[0]
            t = torch.from_numpy(np.ascontiguousarray(
                np.transpose(xb, (0, 2, 1)))).to(self.device,
                                                  non_blocking=True)      # (B, 9, 500)
            if diff:
                t = t[:, :, 1:] - t[:, :, :-1]
            t = F.interpolate(t, size=scale, mode="linear",
                              align_corners=False)                        # (B, 9, scale)
            t = t.reshape(B * 9, 1, scale)
            emb = self.net(t).float()                                     # (B*9, D)
            D = emb.shape[-1]
            emb = emb.reshape(B, 9 * D)
            parts.append(emb)
        out = torch.cat(parts, dim=0)
        del parts
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return out

    def fit_transform(self, X_fit: np.ndarray, X_others: list | None = None):
        """Extract self-ensemble features, fitting the per-view PCA on X_fit.

        Returns (F_fit, [F_other, ...]) where every F is a (n, 2560) float32
        numpy array. Each view is processed end-to-end (MantisV2 extract ->
        standardize/L2/PCA on GPU -> move projected features to CPU) before the
        next view starts, so peak GPU memory stays at one view's worth of raw
        features.
        """
        X_others = list(X_others or [])
        self._blocks = []
        fit_cpu: list[np.ndarray] = []
        other_cpu: list[list[np.ndarray]] = [[] for _ in X_others]

        for scale, diff in SCALES:
            t0 = time.perf_counter()

            F_fit_raw = self._extract(X_fit, scale, diff)
            _sanitize_gpu(F_fit_raw)
            block, Z_fit = _fit_block_gpu(F_fit_raw, PCA_DIM)
            del F_fit_raw
            if self.device == "cuda":
                torch.cuda.empty_cache()
            fit_cpu.append(Z_fit.detach().cpu().numpy().astype(np.float32))
            del Z_fit
            if self.device == "cuda":
                torch.cuda.empty_cache()

            for j, X_o in enumerate(X_others):
                F_o_raw = self._extract(X_o, scale, diff)
                _sanitize_gpu(F_o_raw)
                Z_o = _apply_block_gpu(F_o_raw, block)
                del F_o_raw
                if self.device == "cuda":
                    torch.cuda.empty_cache()
                other_cpu[j].append(Z_o.detach().cpu().numpy().astype(np.float32))
                del Z_o
                if self.device == "cuda":
                    torch.cuda.empty_cache()

            self._blocks.append(block)
            tag = f"scale={scale}{'+diff' if diff else ''}"
            print(f"  [view {tag}] done ({time.perf_counter() - t0:.0f}s)",
                  flush=True)

        F_fit = np.concatenate(fit_cpu, axis=1)
        F_others = [np.concatenate(v, axis=1) for v in other_cpu]
        return F_fit, F_others

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Extract the 2560-d feature for X using the per-view PCA fit earlier."""
        if self._blocks is None:
            raise RuntimeError("call fit_transform() before transform()")
        views: list[np.ndarray] = []
        for (scale, diff), block in zip(SCALES, self._blocks):
            t0 = time.perf_counter()
            F_raw = self._extract(X, scale, diff)
            _sanitize_gpu(F_raw)
            Z = _apply_block_gpu(F_raw, block)
            del F_raw
            if self.device == "cuda":
                torch.cuda.empty_cache()
            views.append(Z.detach().cpu().numpy().astype(np.float32))
            del Z
            if self.device == "cuda":
                torch.cuda.empty_cache()
            tag = f"scale={scale}{'+diff' if diff else ''}"
            print(f"  [view {tag}] done ({time.perf_counter() - t0:.0f}s)",
                  flush=True)
        return np.concatenate(views, axis=1)
