"""FroST (Frozen Self-ensemble with Transduction) end-to-end pipeline for the
SHL recognition challenge 2026, by team LocoFusion.

One command runs the full L0 / L1 / L2 information-access pipeline from a
single frozen MantisV2 feature-extraction pass:

  1. L0 / L1 / L2 information-access experiment.
     L0 (strict single-source): train the linear head on User 1 only and
        evaluate on the held-out users -- a pure cross-user generalization test.
     L1 (multi-source supervised): additionally train on labeled validation
        frames and report pooled out-of-fold macro-F1 over time-block folds.
     L2 (test-time transduction): add one anchored label propagation step on
        top of L1 over a position-weighted mutual-kNN graph of the frozen
        features (see shl/transduction.py).
  2. Confusion matrix of the L2 out-of-fold predictions, saved as a figure --
     the "full FroST system" view used in the paper's Fig. 3.
  3. Per-class F1 table for L0 / L1 / L2 (the paper's Fig. 4 data).
  4. Test-set inference: retrain the head on all labeled trainval data,
     predict the test split, apply the L2 test-time transduction step over
     (validation + test), and write the challenge submission file.

Usage:
    python run.py [--device cuda|cpu]

All artifacts are written to the results/ directory. If the test split is
absent under data/, the test stage is skipped automatically; the L1 and L2
evaluation on validation still runs.
"""
from __future__ import annotations
import argparse
import json
import time

import numpy as np

from shl import config as C
from shl import data as D
from shl import cv
from shl.metrics import macro_f1, confusion_matrix, per_class_f1
from shl.mantis import MantisSelfEnsemble
from shl.head import fit_predict_proba
from shl import transduction as T

N_FOLDS = 5


# ---------------------------------------------------------------------------
# Stage 1: L0 / L1 / L2 information-access experiment
# ---------------------------------------------------------------------------

def stage_L0L1(F_u1, y_u1, F_val, y_val, fold, device):
    """Run the L0 and L1 evaluations. Returns (results, L0 pred, L1 pred, L1 proba)."""
    print("\n" + "=" * 70)
    print("Stage 1a -- L0 / L1 information-access experiment")
    print("=" * 70, flush=True)

    # L0: train on User 1 only, evaluate on the held-out users.
    pred_L0 = fit_predict_proba(F_u1, y_u1, F_val, device=device).argmax(1)
    f1_L0 = macro_f1(y_val, pred_L0)
    print(f"  L0 (strict single-source)    macro-F1 = {f1_L0:.4f}", flush=True)

    # L1: pooled out-of-fold over time-block folds; each held-out block is
    # scored by a head trained on User 1 plus the other validation blocks.
    pred_L1 = np.zeros(len(y_val), dtype=np.int64)
    P_L1 = np.zeros((len(y_val), C.N_CLASSES), dtype=np.float32)
    for k in range(N_FOLDS):
        test = fold == k
        X_tr = np.concatenate([F_u1, F_val[~test]])
        y_tr = np.concatenate([y_u1, y_val[~test]])
        P_L1[test] = fit_predict_proba(X_tr, y_tr, F_val[test], device=device)
        pred_L1[test] = P_L1[test].argmax(1)
    f1_L1 = macro_f1(y_val, pred_L1)
    print(f"  L1 (multi-source supervised) macro-F1 = {f1_L1:.4f}", flush=True)

    gain = (f1_L1 - f1_L0) * 100
    print(f"  L0 -> L1 gain = {gain:+.2f} pp "
          f"(labeled target-domain supervision)", flush=True)

    results = {
        "L0_macro_f1": round(f1_L0, 4),
        "L1_macro_f1": round(f1_L1, 4),
        "L1_minus_L0_pp": round(gain, 2),
        "n_train_u1": int(len(y_u1)),
        "n_validation": int(len(y_val)),
        "n_folds": N_FOLDS,
    }
    return results, pred_L0, pred_L1, P_L1


def stage_L2(F_val, y_val, P_L1, pred_L1, fold, pos_val, device):
    """Apply L2 test-time transduction to the L1 OOF predictions.

    For each held-out fold we treat the other folds as labeled seeds and the
    held-out fold as the unlabeled query, anchored to the L1 head probabilities
    that were already produced in stage_L0L1. The graph and position posteriors
    are built once over all validation frames -- only the seed/query partition
    changes between folds.
    """
    print("\n" + "=" * 70)
    print("Stage 1b -- L2 test-time transduction (validation OOF)")
    print("=" * 70, flush=True)

    R = T.position_posteriors_oof(F_val, pos_val, fold, n_folds=N_FOLDS)
    S = T.build_position_weighted_graph(F_val, R, device=device)
    pred_L2 = pred_L1.copy()
    for k in range(N_FOLDS):
        te = fold == k
        seed_mask = ~te
        smoothed = T.anchored_diffusion(
            S, P_L1[te], y_val[seed_mask].astype(np.int64), seed_mask)
        pred_L2[te] = smoothed
    f1_L2 = macro_f1(y_val, pred_L2)
    f1_L1 = macro_f1(y_val, pred_L1)
    changed = int((pred_L2 != pred_L1).sum())
    changed_acc = float((pred_L2[pred_L2 != pred_L1]
                         == y_val[pred_L2 != pred_L1]).mean()) if changed else 0.0
    print(f"  L2 (transductive)            macro-F1 = {f1_L2:.4f}", flush=True)
    print(f"  L1 -> L2 gain = {(f1_L2 - f1_L1) * 100:+.2f} pp", flush=True)
    print(f"  changed labels = {changed} / {len(y_val)} "
          f"({changed / len(y_val):.4f}); changed-label precision = {changed_acc:.4f}",
          flush=True)
    info = {
        "L2_macro_f1": round(f1_L2, 4),
        "L2_minus_L1_pp": round((f1_L2 - f1_L1) * 100, 2),
        "n_changed": changed,
        "frac_changed": round(changed / len(y_val), 4),
        "changed_label_precision": round(changed_acc, 4),
    }
    return info, pred_L2


# ---------------------------------------------------------------------------
# Stage 2: confusion matrix of the L2 OOF predictions (paper Fig. 3)
# ---------------------------------------------------------------------------

def stage_confusion(y_val, pred_L1, pred_L2):
    """Save row-normalized confusion matrices for both L1 and L2 OOF predictions.

    The L2 figure is the "full FroST system" panel used in the paper
    (Fig. 3). The L1 confusion matrix is also written as a reference.
    """
    print("\n" + "=" * 70)
    print("Stage 2 -- confusion matrix (L2 out-of-fold, paper Fig. 3)")
    print("=" * 70, flush=True)
    _save_confusion(y_val, pred_L1, "L1", "confusion_matrix_L1")
    _save_confusion(y_val, pred_L2, "L2 (transductive)", "confusion_matrix")


def _save_confusion(y_true, y_pred, title_suffix, stem):
    M = confusion_matrix(y_true, y_pred)
    row_norm = M / M.sum(axis=1, keepdims=True).clip(1)

    json_out = C.RESULTS_DIR / f"{stem}.json"
    json_out.write_text(json.dumps({
        "classes": C.CLASS_NAMES,
        "macro_f1": round(macro_f1(y_true, y_pred), 4),
        "confusion_counts": M.tolist(),
        "confusion_row_normalized": row_norm.round(4).tolist(),
    }, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(row_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(C.N_CLASSES))
    ax.set_yticks(range(C.N_CLASSES))
    ax.set_xticklabels(C.CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(C.CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"FroST -- {title_suffix} out-of-fold confusion matrix")
    for i in range(C.N_CLASSES):
        for j in range(C.N_CLASSES):
            v = row_norm[i, j]
            if v >= 0.005:
                ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center",
                        fontsize=8, color="white" if v > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row-normalized rate")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = C.RESULTS_DIR / f"{stem}.{ext}"
        fig.savefig(path, dpi=200)
        print(f"  saved -> {path}", flush=True)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Stage 3: per-class report for L0 / L1 / L2 (paper Fig. 4 data)
# ---------------------------------------------------------------------------

def stage_perclass(y_val, pred_L0, pred_L1, pred_L2):
    """Write per-class F1, recall, precision for L0 / L1 / L2 to a JSON file."""
    print("\n" + "=" * 70)
    print("Stage 3 -- per-class L0 / L1 / L2 report (paper Fig. 4)")
    print("=" * 70, flush=True)

    rows = []
    for name, pred in (("L0", pred_L0), ("L1", pred_L1), ("L2", pred_L2)):
        M = confusion_matrix(y_val, pred)
        f1 = per_class_f1(M)
        recall = np.diag(M) / M.sum(axis=1).clip(1)
        precision = np.diag(M) / M.sum(axis=0).clip(1)
        rows.append({
            "level": name,
            "macro_f1": round(float(f1.mean()), 4),
            "per_class_f1": [round(float(x), 4) for x in f1],
            "per_class_recall": [round(float(x), 4) for x in recall],
            "per_class_precision": [round(float(x), 4) for x in precision],
        })
    out = {
        "classes": C.CLASS_NAMES,
        "levels": rows,
        "L1_minus_L0_pp": round((rows[1]["macro_f1"] - rows[0]["macro_f1"]) * 100, 2),
        "L2_minus_L1_pp": round((rows[2]["macro_f1"] - rows[1]["macro_f1"]) * 100, 2),
    }
    path = C.RESULTS_DIR / "perclass.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  saved -> {path}", flush=True)
    for r in rows:
        per_class = "  ".join(f"{c}={v:.3f}" for c, v in
                              zip(C.CLASS_NAMES, r["per_class_f1"]))
        print(f"  {r['level']} macro-F1={r['macro_f1']:.4f}  {per_class}", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: test-set inference with L2 test-time transduction
# ---------------------------------------------------------------------------

def _test_split_present() -> bool:
    base = C.DATA_DIR / "test"
    return all((base / f"{ch}.txt").exists() for ch in C.CHANNELS)


def _write_submission(frame_pred_0based: np.ndarray, path) -> None:
    """Write the official submission file: N_TEST rows x FRAME_LEN columns.

    Each row repeats one frame's predicted class (1..8) across all 500 samples,
    comma-separated, matching the SHL Challenge 2026 submission format.
    """
    yp = np.asarray(frame_pred_0based).astype(int).ravel()
    if yp.shape[0] != C.N_TEST:
        raise ValueError(f"expected {C.N_TEST} predictions, got {yp.shape[0]}")
    matrix = np.repeat((yp + 1)[:, None], C.FRAME_LEN, axis=1)
    np.savetxt(path, matrix, fmt="%d", delimiter=",")


def stage_test(se, mag_clip, F_u1, y_u1, pos_u1, F_val, y_val, pos_val, device):
    """Retrain on all labeled trainval data, predict the test split, then apply
    the L2 test-time transduction step over (validation + test) and write the
    submission.
    """
    print("\n" + "=" * 70)
    print("Stage 4 -- test-set inference (L2 transductive submission)")
    print("=" * 70, flush=True)

    if not _test_split_present():
        print("  test split not found under data/test/ -- skipping this stage.",
              flush=True)
        return

    print("  loading test split ...", flush=True)
    X_test, _ = D.load_split("test")
    D.apply_mag_clip(X_test, mag_clip)
    print(f"  extracting MantisV2 features for {len(X_test)} test windows ...",
          flush=True)
    F_test = se.transform(X_test)
    del X_test

    # ---- L1 base test prediction (trained on full U1 + all validation) ----
    F_tr = np.concatenate([F_u1, F_val])
    y_tr = np.concatenate([y_u1, y_val])
    P_test = fit_predict_proba(F_tr, y_tr, F_test, device=device)
    base_test = P_test.argmax(1)
    print(f"  L1 base distribution = "
          f"{np.bincount(base_test, minlength=C.N_CLASSES).tolist()}", flush=True)

    # ---- L2 test-time transduction over (validation + test) -------------
    print("  fitting test position posteriors and combined-graph diffusion ...",
          flush=True)
    F_lab = np.concatenate([F_u1, F_val])
    pos_lab = np.concatenate([pos_u1, pos_val])
    R_eval = T.position_posteriors(F_lab, pos_lab,
                                   np.concatenate([F_val, F_test]))
    R_val, R_test = R_eval[:len(F_val)], R_eval[len(F_val):]
    smoothed_test = T.smooth_l2(
        F_seed=F_val, y_seed=y_val, pos_seed=pos_val,
        F_eval=F_test, pos_eval=None, P_eval=P_test,
        device=device, R_seed=R_val, R_eval=R_test)
    changed = int((smoothed_test != base_test).sum())
    print(f"  L2 changed = {changed} / {len(base_test)} "
          f"({changed / len(base_test):.4f}); "
          f"L2 distribution = "
          f"{np.bincount(smoothed_test, minlength=C.N_CLASSES).tolist()}",
          flush=True)

    out = C.RESULTS_DIR / "predictions_test.txt"
    _write_submission(smoothed_test, out)
    print(f"  saved submission ({C.N_TEST} x {C.FRAME_LEN}) -> {out}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="FroST SHL 2026 pipeline")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None,
                        help="compute device (default: cuda if available)")
    args = parser.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    print(f"FroST pipeline | device={device} | data={C.DATA_DIR}", flush=True)
    if device == "cpu":
        print("WARNING: no GPU detected -- feature extraction will be very slow.",
              flush=True)

    # ---- Load data and clip magnetometer spikes ----
    print("\nloading train (User 1) and validation (Users 2/3) splits ...", flush=True)
    X_u1, y_u1 = D.load_split("train")
    X_val, y_val = D.load_split("validation")
    y_u1 = y_u1.astype(np.int64)
    y_val = y_val.astype(np.int64)
    print(f"  train      X={X_u1.shape}  validation X={X_val.shape}", flush=True)

    mag_clip = D.compute_mag_clip(X_u1)
    D.apply_mag_clip(X_u1, mag_clip)
    D.apply_mag_clip(X_val, mag_clip)

    # ---- Frozen MantisV2 self-ensemble features (PCA fit on User 1) ----
    print("\nextracting frozen MantisV2 self-ensemble features ...", flush=True)
    t_feat = time.perf_counter()
    se = MantisSelfEnsemble(device=device)
    F_u1, (F_val,) = se.fit_transform(X_u1, [X_val])
    del X_u1, X_val
    print(f"  feature matrices: train {F_u1.shape}  validation {F_val.shape}  "
          f"({time.perf_counter() - t_feat:.0f}s)", flush=True)

    # Time-block folds over the three validation positions (Bag, Hips, Torso).
    fold = cv.segmented_fold_ids([C.N_VAL_PER_POS] * 3, n_folds=N_FOLDS, seed=0)
    # Position ids implied by the position-major concatenation order.
    pos_u1 = np.repeat(np.arange(3), C.N_TRAIN_PER_POS).astype(np.int64)
    pos_val = np.repeat(np.arange(3), C.N_VAL_PER_POS).astype(np.int64)

    # ---- Run the four stages ----
    L0L1_results, pred_L0, pred_L1, P_L1 = stage_L0L1(
        F_u1, y_u1, F_val, y_val, fold, device)
    L2_info, pred_L2 = stage_L2(F_val, y_val, P_L1, pred_L1, fold, pos_val, device)

    combined = {**L0L1_results, **L2_info}
    out = C.RESULTS_DIR / "L0L1L2_results.json"
    out.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"  saved -> {out}", flush=True)

    stage_confusion(y_val, pred_L1, pred_L2)
    stage_perclass(y_val, pred_L0, pred_L1, pred_L2)
    stage_test(se, mag_clip, F_u1, y_u1, pos_u1, F_val, y_val, pos_val, device)

    print("\n" + "=" * 70)
    print(f"done in {time.perf_counter() - t_start:.0f}s | results -> {C.RESULTS_DIR}",
          flush=True)


if __name__ == "__main__":
    main()
