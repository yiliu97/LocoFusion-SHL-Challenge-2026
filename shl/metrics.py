"""Evaluation metric: 8-class macro-F1 (the official SHL Challenge metric).

The official definition computes per-class recall and precision from the
confusion matrix, then per-class F1, then averages over the 8 classes:
  recall_i    = M[i,i] / sum_j M[i,j]
  precision_j = M[j,j] / sum_i M[i,j]
  F1_i        = 2 * recall_i * precision_i / (recall_i + precision_i)
  macro-F1    = mean_i F1_i
A class whose recall and precision are both 0 contributes F1 = 0.
"""
from __future__ import annotations
import numpy as np

from . import config as C


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return M where M[i, j] = #(true class i, predicted class j)."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    M = np.zeros((C.N_CLASSES, C.N_CLASSES), dtype=np.int64)
    np.add.at(M, (y_true, y_pred), 1)
    return M


def per_class_f1(M: np.ndarray) -> np.ndarray:
    """Per-class F1 (length N_CLASSES) computed from a confusion matrix."""
    row = M.sum(axis=1)
    col = M.sum(axis=0)
    diag = np.diag(M).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(row > 0, diag / row, 0.0)
        precision = np.where(col > 0, diag / col, 0.0)
        denom = recall + precision
        f1 = np.where(denom > 0, 2 * recall * precision / denom, 0.0)
    return f1


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """8-class macro-F1."""
    return float(per_class_f1(confusion_matrix(y_true, y_pred)).mean())
