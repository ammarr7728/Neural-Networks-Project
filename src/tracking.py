"""Experiment log shared with the Experimentation Engineer (same CSV columns)."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

LOG_COLUMNS = [
    'run_id', 'date', 'author', 'study', 'model', 'config_hash',
    'lr', 'batch_size', 'optimizer', 'filters', 'dropout', 'activation',
    'augment', 'use_class_weights', 'epochs', 'patience', 'seed',
    'epochs_run', 'best_epoch', 'train_time_s', 'params',
    'train_loss', 'train_acc', 'val_loss', 'val_acc',
    'val_recall_PNEUMONIA', 'val_recall_NORMAL', 'val_precision_PNEUMONIA',
    'val_f1_PNEUMONIA', 'val_macro_f1', 'val_auc',
]


def config_hash(cfg):
    """Short stable id of a configuration."""
    return hashlib.md5(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]


def read_log(exp_dir):
    """Read experiment_log.csv (empty frame if it does not exist yet)."""
    path = Path(exp_dir) / 'experiment_log.csv'
    if path.exists():
        return pd.read_csv(path, dtype={'config_hash': str, 'run_id': str})
    return pd.DataFrame(columns=LOG_COLUMNS)


def log_run(fields, exp_dir, hash_id):
    """Append one run to the log. If hash_id is already there, nothing is added.

    Returns (run_id, was_added).
    """
    exp_dir = Path(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = read_log(exp_dir)
    hit = log[log['config_hash'] == hash_id]
    if len(hit):
        return hit.iloc[0]['run_id'], False
    run_id = f'run_{len(log) + 1:03d}'
    row = {'run_id': run_id, 'date': datetime.now().strftime('%Y-%m-%d %H:%M'),
           'config_hash': hash_id, **fields}
    out = pd.concat([log, pd.DataFrame([row])], ignore_index=True).reindex(columns=LOG_COLUMNS)
    out.to_csv(exp_dir / 'experiment_log.csv', index=False)
    return run_id, True
