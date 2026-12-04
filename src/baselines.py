"""Trivial and simple learned baselines, plus the shared binary-metrics function."""
import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler


def evaluate_binary(y_true, prob, threshold=0.5):
    """All binary metrics used in the project (PNEUMONIA = positive class 1)."""
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float).ravel()
    if not np.isfinite(prob).all():
        raise ValueError('Predictions contain NaN/inf: the model probably diverged')
    pred = (prob >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum()); fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum()); fp = int(((pred == 1) & (y_true == 0)).sum())
    try:
        auc = roc_auc_score(y_true, prob)
    except ValueError:
        auc = float('nan')
    return {
        'acc': accuracy_score(y_true, pred),
        'recall_PNEUMONIA': recall_score(y_true, pred, pos_label=1, zero_division=0),
        'recall_NORMAL': recall_score(y_true, pred, pos_label=0, zero_division=0),
        'precision_PNEUMONIA': precision_score(y_true, pred, pos_label=1, zero_division=0),
        'f1_PNEUMONIA': f1_score(y_true, pred, pos_label=1, zero_division=0),
        'macro_f1': f1_score(y_true, pred, average='macro', zero_division=0),
        'auc': auc, 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
    }


def downsample_flat(X, size=(64, 64), chunk=512):
    """Resize images to `size` and flatten to vectors (chunked to save memory)."""
    parts = [tf.image.resize(X[i:i + chunk], size).numpy().reshape(len(X[i:i + chunk]), -1)
             for i in range(0, len(X), chunk)]
    return np.concatenate(parts)


def run_baselines(X_train, y_train, X_val, y_val, seed=42):
    """Fit both baselines on TRAIN only and score them on VALIDATION.

    1. Majority class (trivial).  2. Class-weighted logistic regression on 64x64
    pixels with a StandardScaler fitted on the training set only.
    Returns {name: {'prob': ..., 'metrics': ...}}.
    """
    majority = int(np.bincount(y_train).argmax())
    prob_major = np.full(len(y_val), float(majority))

    scaler = StandardScaler().fit(downsample_flat(X_train))
    clf = LogisticRegression(max_iter=2000, class_weight='balanced', random_state=seed)
    clf.fit(scaler.transform(downsample_flat(X_train)), y_train)
    prob_lr = clf.predict_proba(scaler.transform(downsample_flat(X_val)))[:, 1]

    return {
        'Majority class': {'prob': prob_major, 'metrics': evaluate_binary(y_val, prob_major), 'params': 0},
        'LogReg balanced (64x64)': {'prob': prob_lr, 'metrics': evaluate_binary(y_val, prob_lr),
                                    'params': int(clf.coef_.size + 1)},
    }
