"""Training runs, ablations, 3-seed studies, final runs and the manual GradientTape step.

Command line (from the repo root):
    python -m src.architect_train --config configs/model_b.json --dataset-dir <chest_xray_clean/all> \
        --manifest experiments/split_manifest_seed_42.csv --author "Your Name"

This file is the Model Architect's runner (Models B and C, ablations, final runs). The team's
src/train.py (custom CNN, role 1) is a different file.
Only the TRAIN and VALIDATION images are ever loaded here. The test images are never read:
the test set is reserved for the Evaluation Engineer.

Changes in this version (Model Architect review):
  * author is mandatory (no more "YOUR NAME" rows in the log);
  * saved models are exported WITHOUT optimizer state (smaller files);
  * run_seed_sweep: any ablation over several seeds, with mean +- std;
  * run_final also runs the B_long control with the same 3 seeds;
  * select_reference: model selection only from seed-42 reference runs.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.utils.class_weight import compute_class_weight

from src import data, experiment_log as log_utils
from src import models_transfer as M

VARIANTS = ("B", "C", "B_long")
# B      : frozen backbone, head trained.
# C      : B's head stage, then last conv block unfrozen with a small LR.
# B_long : control for C. Same extra epochs and same small LR as C, but the
#          backbone stays frozen, so "C vs B_long" isolates the effect of
#          unfreezing (C vs B alone would also include extra training).
ARCH_KEYS = ("backbone", "units", "activation", "dropout", "use_batchnorm", "initializer")
SEEDS = (42, 123, 2026)


def load_json(path):
    """Read a JSON file."""
    return json.loads(Path(path).read_text())


def load_arrays(dataset_dir=None, manifest=None, npz_dir=None):
    """Return ({'train': (X, y), 'validation': (X, y)}, class_weights).

    Reads the team's FROZEN patient-level split (experiments/split_manifest_seed_42.csv,
    column final_split) instead of splitting again, so every role uses the same data.
    Only train and validation images are opened; test rows are counted but never read.
    Preprocessing and class weights come from the Data Engineer's src/data.py.
    """
    if npz_dir:                                   # optional: arrays saved earlier
        arrays = {}
        for name in ("train", "validation"):
            z = np.load(Path(npz_dir) / f"{name}_data.npz")
            arrays[name] = (z["X"], z["y"])
        y = arrays["train"][1]
        classes = np.unique(y)
        w = compute_class_weight("balanced", classes=classes, y=y)
        return arrays, {int(c): float(x) for c, x in zip(classes, w)}
    if not (dataset_dir and manifest):
        raise ValueError("Give dataset_dir and manifest (or npz_dir)")

    df = pd.read_csv(manifest)
    for col in ("filename", "label", "hash", "patient_id", "final_split"):
        if df[col].isna().any():
            raise ValueError(f"Manifest has missing values in {col!r}")
    names = {0: "NORMAL", 1: "PNEUMONIA"}
    df["class_name"] = df["label"].map(names)
    if df["class_name"].isna().any():
        raise ValueError("Unknown label in manifest (expected 0 and 1)")
    df["path"] = [str(Path(dataset_dir) / c / str(f)) for c, f in zip(df["class_name"], df["filename"])]
    if df["hash"].duplicated().any():
        raise ValueError("Duplicate image hashes in manifest")
    if not df["final_split"].isin(["train", "validation", "test"]).all():
        raise ValueError("Invalid split name in manifest")

    train_df = df[df["final_split"] == "train"].copy()
    val_df = df[df["final_split"] == "validation"].copy()
    patients = set(train_df["patient_id"]) & set(val_df["patient_id"])
    assert not patients, f"Patient leak between train and validation: {sorted(patients)[:5]}"
    missing = [p for p in pd.concat([train_df, val_df])["path"] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, first: {missing[0]}")

    arrays = {"train": data.process_split(train_df), "validation": data.process_split(val_df)}
    print("train", arrays["train"][0].shape, "| validation", arrays["validation"][0].shape,
          "| test images (not loaded):", int((df["final_split"] == "test").sum()))
    return arrays, data.get_class_weights(train_df)


def n_trainable(model):
    """Number of trainable parameters of a model."""
    return int(sum(np.prod(v.shape) for v in model.trainable_variables))


def make_optimizer(name, lr):
    """SGD, SGD with momentum, or Adam."""
    if name == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=lr)
    if name == "sgd_momentum":
        return tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    if name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=lr)
    raise ValueError(f"Unknown optimizer: {name}")


def fit_stage(model, config, lr, epochs, train_ds, val_ds, class_weights):
    """Compile and train one stage with early stopping on validation loss."""
    model.compile(optimizer=make_optimizer(config["optimizer"], lr),
                  loss="binary_crossentropy", metrics=["accuracy"])
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=config["patience"], restore_best_weights=True)
    return model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                     class_weight=class_weights if config["use_class_weights"] else None,
                     callbacks=[early_stop], verbose=1).history


def save_deploy_model(model, config, path):
    """Save a model WITHOUT optimizer state (Adam moments double the file size).

    Builds a fresh, never-trained copy of the same architecture, copies the
    trained weights into it and saves that copy. Works in Keras 2 and 3.
    """
    fresh = M.build_model_b({k: config[k] for k in ARCH_KEYS})
    fresh.set_weights(model.get_weights())
    fresh.save(path)


def run_experiment(config, arrays, class_weights, out_dir, study="",
                   author="", save_model=False):
    """Train one configuration and log one row. Identical configs are skipped."""
    if not author:
        raise ValueError("author is required: put your real name in the log")
    out_dir = Path(out_dir)
    log_file = out_dir / "experiment_log.csv"
    curves_dir, models_dir = out_dir / "curves", out_dir / "models"
    curves_dir.mkdir(parents=True, exist_ok=True)
    config = dict(config)
    assert config["variant"] in VARIANTS, config["variant"]

    log = log_utils.read_log(log_file)
    previous = log_utils.find_run(log, config)
    if previous:
        print("Configuration already exists. Skipping.")
        return previous

    (X_train, y_train), (X_val, y_val) = arrays["train"], arrays["validation"]
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(config["seed"])
    model = M.build_model_b({k: config[k] for k in ARCH_KEYS})
    train_ds = data.make_dataset(X_train, y_train, training=True,
                                 augment=config["augment"], batch_size=config["batch_size"])
    val_ds = data.make_dataset(X_val, y_val, batch_size=config["batch_size"])

    start = time.time()
    hist = last = fit_stage(model, config, config["lr"], config["epochs"],
                            train_ds, val_ds, class_weights)           # stage 1: head
    if config["variant"] in ("C", "B_long"):                           # stage 2
        if config["variant"] == "C":
            M.unfreeze_last_conv_block(M.get_base(model), config["backbone"])
            print("Trainable params after unfreezing:", f"{n_trainable(model):,}")
        last = fit_stage(model, config, config["lr_finetune"],
                         config["epochs_finetune"], train_ds, val_ds, class_weights)
        hist = {k: hist[k] + last[k] for k in hist}
    train_time = time.time() - start

    best = int(np.argmin(last["val_loss"]))
    probs = np.nan_to_num(model.predict(val_ds, verbose=0).ravel(), nan=0.5)
    preds = (probs >= 0.5).astype(int)
    run_id = f"run_{len(log) + 1:03d}"

    model_file, size_mb = "", None
    if save_model:
        models_dir.mkdir(parents=True, exist_ok=True)
        path = models_dir / f"{run_id}.keras"
        save_deploy_model(model, config, path)
        model_file, size_mb = str(path), round(path.stat().st_size / 1e6, 1)

    row = {
        "run_id": run_id, "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "author": author, "study": study,
        "config_hash": log_utils.config_hash(config), **config,
        "model": f"model_{config['variant'].lower()}_{config['backbone']}",
        "epochs_run": len(hist["loss"]), "best_epoch": best + 1,
        "train_time_s": round(train_time, 1), "params": int(model.count_params()),
        "trainable_params": n_trainable(model),
        "train_loss": last["loss"][best], "train_acc": last["accuracy"][best],
        "val_loss": last["val_loss"][best],
        "val_acc": accuracy_score(y_val, preds),
        "val_recall_PNEUMONIA": recall_score(y_val, preds, pos_label=1, zero_division=0),
        "val_recall_NORMAL": recall_score(y_val, preds, pos_label=0, zero_division=0),
        "val_precision_PNEUMONIA": precision_score(y_val, preds, pos_label=1, zero_division=0),
        "val_f1_PNEUMONIA": f1_score(y_val, preds, pos_label=1, zero_division=0),
        "val_macro_f1": f1_score(y_val, preds, average="macro", zero_division=0),
        "val_auc": roc_auc_score(y_val, probs),
        "model_file": model_file, "model_size_mb": size_mb,
    }
    (curves_dir / f"{run_id}.json").write_text(
        json.dumps({k: [float(x) for x in v] for k, v in hist.items()}))
    log_utils.append_log(log_file, row)
    print(f"\n{run_id} | recall PNEUMONIA {row['val_recall_PNEUMONIA']:.3f} | "
          f"recall NORMAL {row['val_recall_NORMAL']:.3f} | AUC {row['val_auc']:.3f} "
          f"| {train_time:.0f}s")
    return row


def run_sweep(spec, base_config, arrays, class_weights, out_dir, author=""):
    """Change ONE factor of base_config over spec['values']; save the ablation table.

    spec = {"study": name, "factor": config key, "values": [...]}.
    """
    rows = [run_experiment({**base_config, spec["factor"]: v}, arrays, class_weights,
                           out_dir, study=spec["study"], author=author)
            for v in spec["values"]]
    table = pd.DataFrame(rows)
    path = Path(out_dir) / "ablations" / f"{spec['study']}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


METRICS = ["val_recall_PNEUMONIA", "val_recall_NORMAL", "val_macro_f1", "val_auc"]


def run_seed_sweep(spec, base_config, arrays, class_weights, out_dir, author="", seeds=SEEDS):
    """Same as run_sweep, but every value is run with several seeds.

    Returns (all_runs, summary) where summary has mean and std per value, so an
    ablation difference can be compared with the seed-to-seed noise.
    """
    rows = []
    for v in spec["values"]:
        for s in seeds:
            rows.append(run_experiment({**base_config, spec["factor"]: v, "seed": s},
                                       arrays, class_weights, out_dir,
                                       study=spec["study"], author=author))
    table = pd.DataFrame(rows)
    factor = spec["factor"]
    table[factor] = table[factor].astype(str)
    summary = table.groupby(factor, sort=False)[METRICS].agg(["mean", "std"]).round(4)
    path = Path(out_dir) / "ablations"
    path.mkdir(parents=True, exist_ok=True)
    table.to_csv(path / f"{spec['study']}_{len(seeds)}seeds_runs.csv", index=False)
    summary.to_csv(path / f"{spec['study']}_{len(seeds)}seeds_summary.csv")
    return table, summary


def select_reference(log, variant, rules):
    """Pick the best config of one variant from seed-42 reference runs only.

    Final (tag == "final") runs and other seeds are excluded, so the config is
    chosen once, before the 3-seed runs, and not from the best of many seeds.
    """
    ref = log[(log["seed"] == 42) & (log["tag"].fillna("") != "final")]
    return log_utils.select_best(ref, variant, rules)


def run_final(best_b_config, arrays, class_weights, out_dir, seeds=SEEDS,
              author="", lr_finetune=None):
    """Final runs with several seeds: Model B, Model C and the B_long control.

    Models are saved (without optimizer) for the Evaluation Engineer. Returns the
    rows and the mean/std summary (validation metrics only).
    """
    c_config = dict(best_b_config, variant="C")
    long_config = dict(best_b_config, variant="B_long")
    if lr_finetune is not None:
        c_config["lr_finetune"] = lr_finetune
        long_config["lr_finetune"] = lr_finetune
    rows = []
    for name, cfg in (("final_model_b", best_b_config), ("final_model_c", c_config),
                      ("final_model_b_long", long_config)):
        for seed in seeds:
            rows.append(run_experiment(dict(cfg, seed=seed, tag="final"), arrays,
                                       class_weights, out_dir, study=name,
                                       author=author, save_model=True))
    summary = log_utils.summarize_seeds(rows)
    summary.to_csv(Path(out_dir) / "model_b_c_seed_summary.csv")
    return rows, summary


def manual_training_demo(model, X, y, steps=30, lr=1e-3, batch_size=32, seed=42):
    """Spec 3.4: one manual training step with tf.GradientTape, repeated on one batch.

    Each step = forward pass (dropout active) -> loss -> gradients -> update.
    The same batch is reused on purpose: the model memorises it, which proves the
    gradients and the update are correct. Dropout makes single steps noisy, so the
    mean of the last 5 steps is compared with the mean of the first 5.
    """
    idx = np.random.default_rng(seed).choice(len(X), size=batch_size, replace=False)
    xb = tf.constant(X[idx])
    yb = tf.constant(y[idx].reshape(-1, 1).astype("float32"))
    loss_fn = tf.keras.losses.BinaryCrossentropy()
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    @tf.function
    def step(x, t):
        with tf.GradientTape() as tape:
            preds = model(x, training=True)                # 1. forward pass
            loss = loss_fn(t, preds)                       # 2. loss
        grads = tape.gradient(loss, model.trainable_variables)             # 3. gradients
        optimizer.apply_gradients(zip(grads, model.trainable_variables))   # 4. update
        return loss

    losses = [float(step(xb, yb)) for _ in range(steps)]
    assert np.mean(losses[-5:]) < np.mean(losses[:5]), "loss did not decrease"
    return losses


def time_per_sample_ms(model_path, X, n=100):
    """Average single-image inference time in milliseconds (reload from disk)."""
    model = tf.keras.models.load_model(model_path)
    imgs = tf.constant(X[:n])
    model(imgs[:1], training=False)                        # warm-up
    start = time.time()
    for i in range(n):
        model(imgs[i:i + 1], training=False).numpy()
    return (time.time() - start) / n * 1000


def main():
    """Run one experiment/ablation described by a JSON file in configs/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-dir", help="folder with NORMAL/ and PNEUMONIA/ (chest_xray_clean/all)")
    parser.add_argument("--manifest", default="experiments/split_manifest_seed_42.csv")
    parser.add_argument("--npz-dir")
    parser.add_argument("--out-dir", default="experiments/architect")
    parser.add_argument("--author", required=True)
    parser.add_argument("--seeds", type=int, default=1,
                        help="3 = run a sweep with seeds 42, 123, 2026")
    args = parser.parse_args()

    spec = load_json(args.config)
    base = load_json(spec.get("base", "configs/base.json"))
    config = {**base, **spec.get("overrides", {})}
    arrays, class_weights = load_arrays(args.dataset_dir, args.manifest, args.npz_dir)
    if "sweep" in spec:
        sweep = {"study": spec["study"], **spec["sweep"]}
        if args.seeds > 1:
            run_seed_sweep(sweep, config, arrays, class_weights, args.out_dir,
                           args.author, seeds=SEEDS[:args.seeds])
        else:
            run_sweep(sweep, config, arrays, class_weights, args.out_dir, args.author)
    else:
        run_experiment(config, arrays, class_weights, args.out_dir,
                       study=spec["study"], author=args.author)


if __name__ == "__main__":
    main()
