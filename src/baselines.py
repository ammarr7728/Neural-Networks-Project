"""Baselines for chest X-ray pneumonia detection (Role 3: Baseline & Analysis Engineer).

1. Trivial baseline  : always predict the majority class of the TRAIN set.
2. Learned baselines : (a) logistic regression on 32x32 pixels,
                       (b) single-hidden-layer MLP (Keras) on 64x64 pixels.

Scalers are fitted on TRAIN only. Models are selected/reported on VALIDATION; the
test set is touched only when --eval-test is passed (once, at the very end).

Usage:
    python -m src.baselines                 # validation metrics
    python -m src.baselines --eval-test     # also test metrics (final run only)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data_utils import ROOT, SEED, downsample, load_splits
from src.metrics import evaluate_binary

RESULTS = ROOT / "results"


def majority_baseline(y_train, y_eval) -> dict:
    """Predict the most frequent TRAIN class for every sample."""
    majority = int(np.bincount(y_train).argmax())
    prob = np.full(len(y_eval), float(majority))  # constant -> AUC undefined (nan)
    return evaluate_binary(y_eval, prob)


def _flat(X, factor):
    return downsample(X, factor).reshape(len(X), -1) / 255.0


def logistic_baseline(data, eval_sets, class_weight=None, C=1.0, seed=SEED):
    """Logistic regression on 32x32 flattened pixels, StandardScaler fitted on train only."""
    t0 = time.time()
    scaler = StandardScaler().fit(_flat(data["X_train"], 4))
    Xtr = scaler.transform(_flat(data["X_train"], 4))
    clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=2000, random_state=seed)
    clf.fit(Xtr, data["y_train"])
    out = {"train_time_s": time.time() - t0, "params": int(clf.coef_.size + 1)}
    for name, (X, y) in eval_sets.items():
        out[name] = evaluate_binary(y, clf.predict_proba(scaler.transform(_flat(X, 4)))[:, 1])
    return out


def mlp_baseline(data, eval_sets, units=64, epochs=30, batch=32, lr=1e-3, seed=SEED, balanced=False):
    """Single-hidden-layer MLP (64x64 pixels -> Dense(units, relu) -> Dense(1, sigmoid))."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    Xtr = _flat(data["X_train"], 2).astype("float32")
    Xva = _flat(data["X_val"], 2).astype("float32")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(Xtr.shape[1],)),
        tf.keras.layers.Dense(units, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy")
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    cw = None
    if balanced:  # same class weighting as Model A, for a fair comparison
        from sklearn.utils.class_weight import compute_class_weight
        w = compute_class_weight("balanced", classes=np.array([0, 1]), y=data["y_train"])
        cw = {0: float(w[0]), 1: float(w[1])}
    t0 = time.time()
    model.fit(Xtr, data["y_train"], validation_data=(Xva, data["y_val"]),
              epochs=epochs, batch_size=batch, class_weight=cw, callbacks=[es], verbose=0)
    out = {"train_time_s": time.time() - t0, "params": int(model.count_params())}
    for name, (X, y) in eval_sets.items():
        out[name] = evaluate_binary(y, model.predict(_flat(X, 2).astype("float32"), verbose=0).ravel())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-test", action="store_true", help="also evaluate on the TEST set (final run only)")
    ap.add_argument("--skip-mlp", action="store_true", help="skip the Keras MLP baseline")
    args = ap.parse_args()

    d = load_splits()
    eval_sets = {"val": (d["X_val"], d["y_val"])}
    if args.eval_test:
        eval_sets["test"] = (d["X_test"], d["y_test"])

    results = {"majority_class": {n: majority_baseline(d["y_train"], y) for n, (_, y) in eval_sets.items()}}
    results["logistic_regression"] = logistic_baseline(d, eval_sets)
    results["logistic_regression_balanced"] = logistic_baseline(d, eval_sets, class_weight="balanced")
    if not args.skip_mlp:
        results["mlp_1hidden"] = mlp_baseline(d, eval_sets)
        results["mlp_1hidden_balanced"] = mlp_baseline(d, eval_sets, balanced=True)

    RESULTS.mkdir(exist_ok=True)
    for name, res in results.items():
        (RESULTS / f"baseline_{name}.json").write_text(json.dumps(res, indent=2))
        for split in eval_sets:
            m = res[split] if split in res else res
            print(f"{name:32s} {split:4s} acc={m['accuracy']:.3f} recall(PNEU)={m['recall_pneumonia']:.3f} "
                  f"recall(NORM)={m['recall_normal']:.3f} macroF1={m['macro_f1']:.3f} AUC={m['auc']:.3f}")


if __name__ == "__main__":
    main()
