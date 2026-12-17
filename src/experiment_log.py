"""Experiment table: reading, appending, hashing, model selection, seed summary.

Only pandas/numpy are used here, so these functions can be unit-tested
without TensorFlow (see tests/).
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

LOG_COLUMNS = [
    "run_id", "date", "author", "study", "config_hash", "model", "variant",
    "backbone", "lr", "lr_finetune", "batch_size", "optimizer", "dropout",
    "activation", "units", "use_batchnorm", "initializer", "augment",
    "use_class_weights", "epochs", "epochs_finetune", "patience", "seed", "tag",
    "epochs_run", "best_epoch", "train_time_s", "params", "trainable_params",
    "train_loss", "train_acc", "val_loss", "val_acc",
    "val_recall_PNEUMONIA", "val_recall_NORMAL", "val_precision_PNEUMONIA",
    "val_f1_PNEUMONIA", "val_macro_f1", "val_auc", "model_file", "model_size_mb",
]


def config_hash(config):
    """Short hash of a configuration; identical configs are never re-run."""
    return hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]


def read_log(log_file):
    """Read the experiment table (empty table with the right columns if new)."""
    log_file = Path(log_file)
    if log_file.exists():
        return pd.read_csv(log_file, dtype={"config_hash": str})
    return pd.DataFrame(columns=LOG_COLUMNS)


def append_log(log_file, row):
    """Append one run (dict) to the experiment table and save it."""
    log = read_log(log_file)
    new = pd.DataFrame([row])
    log = new if log.empty else pd.concat([log, new], ignore_index=True)
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(log_file, index=False)
    return log


def find_run(log, config):
    """Return the logged row of an identical configuration, or None."""
    hit = log[log["config_hash"] == config_hash(config)]
    return hit.iloc[0].to_dict() if len(hit) else None


def select_best(log, variant, rules):
    """Pick the best validation run of one variant ("B", "C" or "B_long").

    rules (configs/selection.json):
        min_recall_pneumonia / min_recall_normal: a usable model must find
            pneumonia AND must not call everything pneumonia.
        rank_by: columns, best first (all "higher is better").
    Only validation columns exist in the log, so the test set cannot leak in.
    Raises if nothing passes: relax the rule openly, never silently.
    """
    pool = log[(log["variant"] == variant)
               & (log["val_recall_PNEUMONIA"] >= rules["min_recall_pneumonia"])
               & (log["val_recall_NORMAL"] >= rules["min_recall_normal"])]
    if pool.empty:
        raise ValueError(f"No {variant} run satisfies the selection rules {rules}.")
    return pool.sort_values(rules["rank_by"], ascending=False).iloc[0]


def row_to_config(row, reference):
    """Rebuild a run configuration from a log row, typed like `reference`."""
    config = {}
    for key, ref in reference.items():
        value = row[key]
        if isinstance(ref, bool):
            config[key] = str(value).lower() == "true"
        elif isinstance(ref, int):
            config[key] = int(value)
        elif isinstance(ref, float):
            config[key] = float(value)
        else:
            config[key] = str(value)
    return config


def summarize_seeds(rows, metrics=None):
    """Mean and std (ddof=1) of the final metrics over seeds, per variant."""
    metrics = metrics or ["val_recall_PNEUMONIA", "val_recall_NORMAL",
                          "val_macro_f1", "val_auc"]
    df = pd.DataFrame(rows)
    out = df.groupby("variant")[metrics].agg(["mean", "std"])
    out[("n_seeds", "")] = df.groupby("variant").size()
    return out.round(4)