"""Experiment table helpers (spec 3.5). No TensorFlow needed."""
import pandas as pd
import pytest

from src import experiment_log as L

RULES = {"min_recall_pneumonia": 0.95, "min_recall_normal": 0.5,
         "rank_by": ["val_macro_f1", "val_auc"]}


def _log():
    return pd.DataFrame([
        dict(run_id="run_001", variant="B", val_recall_PNEUMONIA=0.97, val_recall_NORMAL=0.90, val_macro_f1=0.95, val_auc=0.99),
        dict(run_id="run_002", variant="B", val_recall_PNEUMONIA=0.99, val_recall_NORMAL=0.30, val_macro_f1=0.97, val_auc=0.99),  # calls everything pneumonia
        dict(run_id="run_003", variant="B", val_recall_PNEUMONIA=0.90, val_recall_NORMAL=0.95, val_macro_f1=0.99, val_auc=0.99),  # misses too much pneumonia
        dict(run_id="run_004", variant="C", val_recall_PNEUMONIA=0.98, val_recall_NORMAL=0.92, val_macro_f1=0.96, val_auc=0.99),
    ])


def test_config_hash_ignores_key_order_and_detects_changes():
    assert L.config_hash({"a": 1, "b": 2}) == L.config_hash({"b": 2, "a": 1})
    assert L.config_hash({"a": 1}) != L.config_hash({"a": 2})


def test_read_append_find_roundtrip(tmp_path):
    path = tmp_path / "log.csv"
    assert list(L.read_log(path).columns) == L.LOG_COLUMNS
    cfg = {"lr": 0.001, "seed": 42}
    L.append_log(path, {"run_id": "run_001", "config_hash": L.config_hash(cfg)})
    log = L.read_log(path)
    assert len(log) == 1
    assert L.find_run(log, cfg)["run_id"] == "run_001"
    assert L.find_run(log, {"lr": 0.1, "seed": 42}) is None


def test_select_best_applies_the_recall_rules():
    assert L.select_best(_log(), "B", RULES)["run_id"] == "run_001"
    assert L.select_best(_log(), "C", RULES)["run_id"] == "run_004"


def test_select_best_raises_when_nothing_passes():
    with pytest.raises(ValueError):
        L.select_best(_log(), "B", dict(RULES, min_recall_pneumonia=0.999))


def test_row_to_config_restores_types():
    ref = {"lr": 0.001, "units": 256, "use_batchnorm": False, "activation": "relu"}
    row = {"lr": "0.01", "units": "128", "use_batchnorm": "True", "activation": "tanh"}
    assert L.row_to_config(row, ref) == {"lr": 0.01, "units": 128, "use_batchnorm": True, "activation": "tanh"}


def test_summarize_seeds_mean_std_n():
    rows = [{"variant": "B", "val_recall_PNEUMONIA": r, "val_recall_NORMAL": 0.9, "val_macro_f1": 0.9, "val_auc": 0.9}
            for r in (0.94, 0.96, 0.98)]
    out = L.summarize_seeds(rows)
    assert out.loc["B", ("val_recall_PNEUMONIA", "mean")] == pytest.approx(0.96)
    assert out.loc["B", ("val_recall_PNEUMONIA", "std")] == pytest.approx(0.02)   # ddof=1
    assert out.loc["B", ("n_seeds", "")] == 3
