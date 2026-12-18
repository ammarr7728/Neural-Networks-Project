"""Shared evaluation metrics for binary NORMAL(0) / PNEUMONIA(1) classification."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)


def evaluate_binary(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Accuracy, confusion matrix, per-class P/R/F1, macro-F1 and AUC.

    Primary metric of the project: recall of PNEUMONIA (a missed case is the costly error).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 and np.ptp(y_prob) > 0 else float("nan")
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "auc": auc,
        "recall_pneumonia": float(r[1]), "precision_pneumonia": float(p[1]), "f1_pneumonia": float(f[1]),
        "recall_normal": float(r[0]), "precision_normal": float(p[0]), "f1_normal": float(f[0]),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
