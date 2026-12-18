"""Milestone 4 helpers: tables, verdicts, final-model selection. pandas/numpy only."""
import json

import numpy as np
import pandas as pd
import pytest

from src import milestone4 as M4

RULES = {"min_recall_pneumonia": 0.95, "min_recall_normal": 0.5, "rank_by": ["val_macro_f1", "val_auc"]}


def _final_log():
    rows = []
    spec = {"B": ("final_model_b", (0.95, 0.96, 0.97), 0.93),
            "B_long": ("final_model_b_long", (0.95, 0.955, 0.96), 0.93),
            "C": ("final_model_c", (0.97, 0.975, 0.98), 0.95)}
    n = 0
    for variant, (study, recalls, f1) in spec.items():
        for seed, rec in zip((42, 123, 2026), recalls):
            n += 1
            rows.append(dict(run_id=f"run_{n:03d}", variant=variant, study=study, seed=seed,
                             val_recall_PNEUMONIA=rec, val_recall_NORMAL=0.95, val_macro_f1=f1,
                             val_auc=0.99, train_time_s=100.0,
                             trainable_params=7_211_009 if variant == "C" else 131_585))
    return pd.DataFrame(rows)


def test_pm_and_md_table():
    assert M4.pm(0.9612, 0.0123) == "0.961 ± 0.012"
    assert M4.pm(0.9, float("nan")) == "0.900 ± n/a"
    md = M4.md_table(pd.DataFrame({"a": [1], "b": ["x"]}))
    assert md.splitlines() == ["| a | b |", "|---|---|", "| 1 | x |"]


def test_ablation_effect_verdicts():
    runs = pd.DataFrame([
        dict(dropout=d, seed=s, val_recall_PNEUMONIA=r, val_macro_f1=f)
        for d, vals in {0.5: [(0.95, 0.94), (0.96, 0.95), (0.97, 0.96)],
                        0.0: [(0.95, 0.90), (0.96, 0.91), (0.97, 0.92)]}.items()
        for s, (r, f) in zip((42, 123, 2026), vals)])
    eff = M4.ablation_effects(runs, "dropout", 0.5)
    by_metric = eff.set_index("metric")
    assert by_metric.loc["recall_PNEUMONIA", "verdict"] == "within seed noise"
    assert by_metric.loc["macro_f1", "verdict"].startswith("larger than seed noise")
    with pytest.raises(KeyError):
        M4.ablation_effects(runs, "dropout", 0.9)


def test_variant_summary_and_paired_differences():
    log = _final_log()
    summary, means = M4.variant_summary(log)
    assert set(summary["variant"]) == {"B", "B_long", "C"}
    assert (summary["seeds"] == 3).all()
    paired = M4.paired_differences(log, "C", "B_long")
    assert list(paired["seed"]) == [42, 123, 2026]
    assert (paired["C - B_long"] > 0).all()


def test_select_final_prefers_c_and_ignores_b_long():
    log = _final_log()
    _, means = M4.variant_summary(log)
    assert M4.select_final(means, RULES) == "C"
    assert M4.pick_seed_run(log, "C", RULES)["seed"] in (42, 123, 2026)
    with pytest.raises(ValueError):
        M4.select_final(means, dict(RULES, min_recall_pneumonia=0.999))


def test_curve_diagnostics_verdicts(tmp_path):
    def curve(train_acc, val_acc):
        n = 6
        return {"loss": [0.3] * n, "val_loss": list(np.linspace(0.3, 0.1, n)),
                "accuracy": [train_acc] * n, "val_accuracy": [val_acc] * n}
    cases = {"run_001": curve(0.80, 0.80),   # underfitting
             "run_002": curve(0.99, 0.94),   # overfitting
             "run_003": curve(0.96, 0.96)}   # good fit
    for rid, h in cases.items():
        (tmp_path / f"{rid}.json").write_text(json.dumps(h))
    rows = pd.DataFrame([dict(run_id=r, variant="B", seed=42) for r in cases])
    diag = M4.curve_diagnostics(tmp_path, rows).set_index("run_id")
    assert diag.loc["run_001", "verdict"] == "underfitting"
    assert diag.loc["run_002", "verdict"] == "overfitting"
    assert diag.loc["run_003", "verdict"] == "good fit"


def test_aggregate_hand_counts_groups_blocks():
    t = pd.DataFrame([dict(layer="block1_conv1", hand=1792, keras=1792, trainable=0),
                      dict(layer="block1_conv2", hand=36928, keras=36928, trainable=0),
                      dict(layer="head_dense", hand=131328, keras=131328, trainable=131328)])
    g = M4.aggregate_hand_counts(t)
    assert list(g["group"]) == ["block1", "head_dense"]
    assert g.loc[0, "hand"] == "38,720" and bool(g["match"].all())
