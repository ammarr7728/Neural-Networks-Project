"""Model A: custom CNN trained from scratch (Role 3: Baseline & Analysis Engineer).

Architecture (input 128x128x1, pixels scaled to [0,1] inside the model):
  Rescaling -> [Conv3x3(32)-ReLU-MaxPool2] -> [Conv3x3(64)-ReLU-MaxPool2]
            -> [Conv3x3(128)-ReLU-MaxPool2] -> GlobalAvgPool -> Dense(64,ReLU)
            -> Dropout(p) -> Dense(1, sigmoid)       loss: binary cross-entropy

Usage (Colab GPU):
    python -m src.model_a --epochs 30 --seed 42
    python -m src.model_a --eval-test      # final run only: also reports test metrics
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from src.data_utils import IMG_SIZE, ROOT, SEED, load_splits
from src.metrics import evaluate_binary

EXP_DIR = ROOT / "experiments"
RESULTS = ROOT / "results"
LOG_FIELDS = ["run_id", "date", "author", "model", "hyperparameters", "seed", "train_time_s", "params",
              "epochs_run", "train_loss", "val_loss", "val_accuracy", "val_recall_pneumonia",
              "val_macro_f1", "val_auc"]


# ----------------------------------------------------------------------------- architecture
def build_model_a(img_size=IMG_SIZE, filters=(32, 64, 128), dense_units=64, dropout=0.5, augment=False):
    """Build Model A. Augmentation layers (if enabled) are active only during training."""
    import tensorflow as tf
    L = tf.keras.layers

    layers = [L.Input(shape=(img_size, img_size, 1))]
    if augment:  # Keras random layers are no-ops at inference
        layers += [L.RandomRotation(0.05), L.RandomZoom(0.1), L.RandomContrast(0.1)]
    layers.append(L.Rescaling(1.0 / 255))
    for f in filters:
        layers += [L.Conv2D(f, 3, padding="same", activation="relu"), L.MaxPooling2D(2)]
    layers += [L.GlobalAveragePooling2D(), L.Dense(dense_units, activation="relu"),
               L.Dropout(dropout), L.Dense(1, activation="sigmoid")]
    return tf.keras.Sequential(layers, name="model_a_cnn")


def hand_param_counts(img_size=IMG_SIZE, filters=(32, 64, 128), dense_units=64):
    """Parameter count per layer from the course formulas (no Keras involved).

    Conv2D = (F*F*C_in + 1) * filters      Dense = inputs*units + units
    Returns list of (layer, output_shape, params).
    """
    rows, c_in, size = [], 1, img_size
    for i, f in enumerate(filters, 1):
        rows.append((f"conv{i}", (size, size, f), (3 * 3 * c_in + 1) * f))
        size //= 2
        rows.append((f"pool{i}", (size, size, f), 0))
        c_in = f
    rows.append(("global_avg_pool", (c_in,), 0))
    rows.append(("dense_hidden", (dense_units,), c_in * dense_units + dense_units))
    rows.append(("dropout", (dense_units,), 0))
    rows.append(("dense_out", (1,), dense_units * 1 + 1))
    return rows


def check_param_counts(model, **kw):
    """Compare hand-computed total against model.count_params(); raise if different."""
    rows = hand_param_counts(**kw)
    hand = sum(r[2] for r in rows)
    assert hand == model.count_params(), f"hand={hand} vs keras={model.count_params()}"
    return rows


# ----------------------------------------------------------------------------- training
def _log_run(row: dict):
    EXP_DIR.mkdir(exist_ok=True)
    path = EXP_DIR / "experiment_log.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def run(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tensorflow as tf
    from sklearn.utils.class_weight import compute_class_weight

    tf.keras.utils.set_random_seed(args.seed)
    d = load_splits()
    # Test arrays are only converted/used when --eval-test is passed (test-set discipline).
    sets = ("train", "val") + (("test",) if args.eval_test else ())
    X = {k: d[f"X_{k}"][..., None].astype("float32") for k in sets}
    y = {k: d[f"y_{k}"] for k in sets}

    model = build_model_a(dropout=args.dropout, augment=args.augment)
    rows = check_param_counts(model, dense_units=64)
    model.summary()
    opt = {"adam": lambda: tf.keras.optimizers.Adam(args.lr),
           "sgd": lambda: tf.keras.optimizers.SGD(args.lr),
           "sgd_momentum": lambda: tf.keras.optimizers.SGD(args.lr, momentum=0.9)}[args.optimizer]()
    model.compile(optimizer=opt, loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.Recall(name="recall"), tf.keras.metrics.AUC(name="auc")])

    cw = None
    if not args.no_class_weights:
        w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y["train"])
        cw = {0: float(w[0]), 1: float(w[1])}
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True)

    run_id = args.run_id or f"modelA_{datetime.now():%Y%m%d_%H%M%S}_s{args.seed}"
    t0 = time.time()
    hist = model.fit(X["train"], y["train"], validation_data=(X["val"], y["val"]), epochs=args.epochs,
                     batch_size=args.batch, class_weight=cw, callbacks=[es], verbose=2)
    train_time = time.time() - t0

    # curves
    EXP_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for a, key in zip(ax, ["loss", "recall"]):
        a.plot(hist.history[key], label="train")
        a.plot(hist.history[f"val_{key}"], label="val")
        a.set_title(key)
        a.set_xlabel("epoch")
        a.legend()
    fig.suptitle(run_id)
    fig.tight_layout()
    fig.savefig(EXP_DIR / f"{run_id}_curves.png", dpi=120)

    best = int(np.argmin(hist.history["val_loss"]))  # epoch restored by EarlyStopping
    res = {"run_id": run_id, "hyperparameters": vars(args), "params": model.count_params(),
           "train_time_s": train_time, "epochs_run": len(hist.history["loss"]), "best_epoch": best + 1,
           "class_weights": cw, "val": evaluate_binary(y["val"], model.predict(X["val"], verbose=0).ravel())}
    if args.eval_test:  # final run only
        res["test"] = evaluate_binary(y["test"], model.predict(X["test"], verbose=0).ravel())
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{run_id}.json").write_text(json.dumps(res, indent=2))
    if args.eval_test or args.save:
        models_dir = ROOT / "models"
        models_dir.mkdir(exist_ok=True)
        model_path = models_dir / f"model_a_{run_id}.keras"
        model.save(model_path)
        print(f"Model saved to: {model_path}")

    v = res["val"]
    _log_run({"run_id": run_id, "date": datetime.now().isoformat(timespec="seconds"), "author": args.author,
              "model": "A_custom_cnn", "hyperparameters": json.dumps(vars(args)), "seed": args.seed,
              "train_time_s": round(train_time, 1), "params": model.count_params(),
              "epochs_run": res["epochs_run"], "train_loss": round(hist.history["loss"][best], 4),
              "val_loss": round(min(hist.history["val_loss"]), 4), "val_accuracy": round(v["accuracy"], 4),
              "val_recall_pneumonia": round(v["recall_pneumonia"], 4), "val_macro_f1": round(v["macro_f1"], 4),
              "val_auc": round(v["auc"], 4)})
    print("VAL metrics:", json.dumps(res["val"], indent=2))
    if "test" in res:
        print("TEST metrics:", json.dumps(res["test"], indent=2))
    return res


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--optimizer", choices=["adam", "sgd", "sgd_momentum"], default="adam")
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--eval-test", action="store_true", help="final run only: also evaluate on TEST")
    ap.add_argument("--save", action="store_true", help="save model to models/model_a_<run_id>.keras")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--author", default="baseline_engineer")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
