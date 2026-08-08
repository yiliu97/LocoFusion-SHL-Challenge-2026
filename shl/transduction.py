"""L2 test-time transduction on the frozen-feature manifold.

The L1 head decodes each window independently. L2 adds one test-time
transduction step on top: a row-stochastic, position-weighted mutual-kNN graph
over the labeled validation windows and the unlabeled evaluation windows,
followed by a few iterations of anchored label propagation. Labeled validation
rows are clamped as hard seeds; unlabeled rows are softly anchored to the L1
head and only allowed to move to one of the L1 head's top-K classes.

Key design choices (validated on the labeled validation stream):
  - mutual-kNN cosine graph with self-loops masked, position-weighted edges
    (w_ij scaled by <R_i, R_j> where R is the 3-way Bag/Hips/Torso posterior);
  - shallow diffusion (5 iterations) with per-node anchor strength clamped to
    [0.3, 0.95] -- low-confidence rows move, high-confidence rows do not;
  - moves restricted to the base head's top-K so the graph cannot relabel into
    a class the linear decoder considers implausible;
  - no global EM / no Sinkhorn prior balancing (both hurt macro-F1).

The module is reused twice in run.py: once for the deployment-like L2
out-of-fold evaluation on validation (confusion matrix and per-class report),
and once for test-time inference (the official submission file).
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import torch

from . import config as C
from .head import fit_predict_proba

K_NEIGHBORS = 20            # neighbours per node in the kNN graph
N_DIFFUSE = 5               # shallow anchored diffusion iterations
TOP_K_MOVE = 3              # smoothed label must be in the L1 top-K
ANC_LO, ANC_HI = 0.3, 0.95  # per-node anchor strength for unlabeled rows
POS_SUBSAMPLE = 60000       # position-classifier training-set cap


# ---------------------------------------------------------------------------
# Position posteriors p(position | z)
# ---------------------------------------------------------------------------

def position_posteriors(F_labeled: np.ndarray, pos_labeled: np.ndarray,
                        F_eval: np.ndarray, *, seed: int = 0,
                        device: str | None = None) -> np.ndarray:
    """Fit a 3-way Bag/Hips/Torso classifier on (subsampled) labeled features.

    Returns p(position | z) for F_eval as a (n_eval, 3) float32 array. Runs the
    GPU multinomial linear head from shl/head.py on at most POS_SUBSAMPLE rows;
    on the SHL features this saturates at about 94% accuracy and the extra
    labeled samples do not move the L2 number. The GPU implementation is ~10x
    faster than the previous sklearn lbfgs fit on a (60k, 2560) feature matrix.
    """
    n = len(pos_labeled)
    if n != len(F_labeled):
        raise ValueError("F_labeled and pos_labeled length mismatch")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=min(POS_SUBSAMPLE, n), replace=False))
    return fit_predict_proba(
        np.ascontiguousarray(F_labeled[idx], np.float32),
        np.asarray(pos_labeled[idx]).astype(np.int64),
        np.ascontiguousarray(F_eval, np.float32),
        n_classes=3, seed=seed, device=device,
    ).astype(np.float32)


def position_posteriors_oof(F: np.ndarray, pos: np.ndarray, fold: np.ndarray,
                            *, n_folds: int,
                            device: str | None = None) -> np.ndarray:
    """Strict per-fold OOF version of position_posteriors.

    For each fold k, fit the position classifier on the other folds and predict
    the held-out fold. Used at L2 evaluation time so the validation positions
    are predicted under the same condition as test positions at submission time.
    Runs on GPU via fit_predict_proba (about 10x faster than sklearn).
    """
    R = np.zeros((len(pos), 3), np.float32)
    for k in range(n_folds):
        te = fold == k
        R[te] = position_posteriors(F[~te], pos[~te], F[te],
                                    seed=int(k), device=device)
    return R


# ---------------------------------------------------------------------------
# Position-weighted mutual-kNN graph -> row-stochastic transition matrix
# ---------------------------------------------------------------------------

def build_position_weighted_graph(F: np.ndarray, R: np.ndarray, *,
                                  k: int = K_NEIGHBORS,
                                  device: str | None = None,
                                  chunk: int = 1024) -> sp.csr_matrix:
    """Build S = D^{-1} W, a row-stochastic position-weighted mutual-kNN graph.

    F: (n, d) feature matrix.  R: (n, 3) position posteriors.
    Edge weight is the cosine similarity (clipped to >= 0) of mutual top-k
    neighbours, multiplied by the inner product of the two endpoints' position
    posteriors. Cosine top-k is computed on the GPU in chunks when available.
    """
    n = F.shape[0]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    Ft = torch.nn.functional.normalize(
        torch.from_numpy(np.ascontiguousarray(F, np.float32)), dim=1).to(device)
    knn = np.empty((n, k), np.int64)
    sim = np.empty((n, k), np.float32)
    for i in range(0, n, chunk):
        s = Ft[i:i + chunk] @ Ft.T                # (b, n)
        rows = torch.arange(s.shape[0], device=device)
        s[rows, i + rows] = -2.0                  # mask self-similarity
        tv, ti = s.topk(k, dim=1)
        knn[i:i + chunk] = ti.cpu().numpy()
        sim[i:i + chunk] = tv.cpu().numpy()
    del Ft
    if device == "cuda":
        torch.cuda.empty_cache()
    rows = np.repeat(np.arange(n), k)
    cols = knn.reshape(-1)
    w = np.clip(sim.reshape(-1), 0.0, None)
    A = sp.csr_matrix((w, (rows, cols)), shape=(n, n))
    M = A.minimum(A.T).tocoo()                    # keep only mutual edges
    pos_weight = (R[M.row] * R[M.col]).sum(axis=1)
    W = sp.csr_matrix((M.data * pos_weight, (M.row, M.col)), shape=(n, n))
    deg = np.asarray(W.sum(axis=1)).ravel() + 1e-8
    return sp.diags(1.0 / deg) @ W


# ---------------------------------------------------------------------------
# Anchored shallow diffusion
# ---------------------------------------------------------------------------

def anchored_diffusion(S: sp.csr_matrix, P_eval: np.ndarray,
                       y_seed: np.ndarray, seed_mask: np.ndarray, *,
                       n_iters: int = N_DIFFUSE,
                       top_k: int = TOP_K_MOVE) -> np.ndarray:
    """Run shallow anchored label propagation and return smoothed predictions.

    Parameters
    ----------
    S          : (n, n) row-stochastic transition matrix (build_position_weighted_graph).
    P_eval     : (n_eval, N_CLASSES) base-head probabilities for the unlabeled rows.
    y_seed     : 1-D int labels for the seed rows, length == seed_mask.sum().
    seed_mask  : (n,) bool, True where a labeled seed is available.
    n_iters    : number of diffusion iterations.
    top_k      : moves are restricted to the base head's top-K classes.

    Returns
    -------
    smoothed 0..N_CLASSES-1 predictions for the eval rows (rows where
    seed_mask is False), in the order they appear in S.
    """
    n = S.shape[0]
    n_classes = P_eval.shape[1]
    seed_idx = np.flatnonzero(seed_mask)
    eval_idx = np.flatnonzero(~seed_mask)
    if seed_idx.size != y_seed.size:
        raise ValueError("y_seed must align with seed_mask")
    if eval_idx.size != P_eval.shape[0]:
        raise ValueError("P_eval must align with the non-seed rows")

    Y = np.zeros((n, n_classes), np.float32)
    Y[seed_idx, y_seed] = 1.0
    Y[eval_idx] = P_eval

    anc = np.ones(n, np.float32)
    anc[eval_idx] = np.clip(P_eval.max(axis=1), ANC_LO, ANC_HI)

    Fm = Y.copy()
    for _ in range(n_iters):
        Fm = anc[:, None] * Y + (1.0 - anc[:, None]) * (S @ Fm)
        # Re-clamp seed rows to their one-hot true labels at every step so the
        # diffusion uses validation labels as hard sources, not soft estimates.
        Fm[seed_idx] = 0.0
        Fm[seed_idx, y_seed] = 1.0

    smoothed = Fm[eval_idx].argmax(axis=1)
    base_pred = P_eval.argmax(axis=1)
    top = np.argsort(-P_eval, axis=1)[:, :top_k]
    # Revert to base argmax when the smoothed label is not in the L1 top-K.
    return np.where((smoothed[:, None] == top).any(axis=1), smoothed, base_pred)


# ---------------------------------------------------------------------------
# Convenience: full L2 step over an arbitrary (labeled, unlabeled) split
# ---------------------------------------------------------------------------

def smooth_l2(F_seed: np.ndarray, y_seed: np.ndarray, pos_seed: np.ndarray,
              F_eval: np.ndarray, pos_eval: np.ndarray | None,
              P_eval: np.ndarray, *, device: str | None = None,
              R_seed: np.ndarray | None = None,
              R_eval: np.ndarray | None = None) -> np.ndarray:
    """Run the full L2 test-time transduction step.

    The labeled (seed) rows come first in the combined graph and are clamped to
    their true class labels; the unlabeled (eval) rows are anchored to P_eval
    (the L1 head's softmax). Returns the smoothed eval predictions.

    If R_seed / R_eval (position posteriors) are not supplied they are fit here
    from (F_seed, pos_seed) with the seed positions as targets and applied to
    F_eval -- this matches the test-time protocol in submit_pipeline.py.
    """
    if R_seed is None or R_eval is None:
        if pos_eval is None:
            raise ValueError("supply pos_eval or precomputed R_seed/R_eval")
        F_lab = np.concatenate([F_seed, F_eval])
        # Seed positions are known from the file layout; eval positions are
        # only used here to size the fitted classifier's input.
        R_lab = position_posteriors(F_seed, pos_seed, F_lab)
        n_seed = len(F_seed)
        R_seed, R_eval = R_lab[:n_seed], R_lab[n_seed:]
    R_all = np.concatenate([R_seed, R_eval])
    F_all = np.concatenate([F_seed, F_eval])
    S = build_position_weighted_graph(F_all, R_all, device=device)
    seed_mask = np.zeros(len(F_all), dtype=bool)
    seed_mask[:len(F_seed)] = True
    return anchored_diffusion(S, P_eval, y_seed.astype(np.int64), seed_mask)
