"""Milestone 4 helpers for the Model Architect work package (pandas/numpy only).

Everything here works on validation numbers that are already in the experiment log:
ablation tables with mean +- std, effect-vs-noise verdicts, frozen-vs-fine-tuned
summary, learning-curve diagnostics, final-model selection and the report section.
The test set is never touched.

Author: Model Architect (role 4)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["val_recall_PNEUMONIA", "val_recall_NORMAL", "val_macro_f1", "val_auc"]

# study name -> (config factor, human label)
ABLATIONS = {
    "ablation_dropout": ("dropout", "Dropout in the head"),
    "ablation_activation": ("activation", "Activation of the hidden layer"),
    "ablation_batchnorm": ("use_batchnorm", "BatchNorm in the head"),
    "ablation_initializer": ("initializer", "Weight initialization"),
    "ablation_backbone": ("backbone", "Backbone (VGG16 vs ResNet-50)"),
}

FINAL_STUDIES = {"B": "final_model_b", "B_long": "final_model_b_long", "C": "final_model_c"}


def pm(mean, std, digits=3):
    """Format 'mean ± std' (std shown as n/a when there is a single run)."""
    if pd.isna(mean):
        return "n/a"
    if pd.isna(std):
        return f"{mean:.{digits}f} ± n/a"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def md_table(df, index=False):
    """Render a DataFrame as a GitHub-style markdown table (no extra packages)."""
    d = df.reset_index() if index else df
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def load_ablation_runs(ablation_dir, study, seeds=3):
    """Read the per-run table written by train.run_seed_sweep (None if missing)."""
    path = Path(ablation_dir) / f"{study}_{seeds}seeds_runs.csv"
    return pd.read_csv(path) if path.exists() else None


def ablation_summary(runs, factor, metrics=METRICS):
    """One row per setting: 'mean ± std' of each validation metric over the seeds."""
    runs = runs.copy()
    runs[factor] = runs[factor].astype(str)
    g = runs.groupby(factor, sort=False)[metrics].agg(["mean", "std"])
    out = pd.DataFrame({factor: g.index, "seeds": runs.groupby(factor, sort=False).size().values})
    for m in metrics:
        out[m.replace("val_", "")] = [pm(a, b) for a, b in zip(g[(m, "mean")], g[(m, "std")])]
    return out.reset_index(drop=True)


def ablation_effects(runs, factor, reference, metrics=("val_recall_PNEUMONIA", "val_macro_f1")):
    """Compare every setting with the reference setting, against seed noise.

    'within seed noise' means |difference of means| <= the larger of the two stds.
    With 3 seeds this is only indicative, and the report must say so.
    """
    runs = runs.copy()
    runs[factor] = runs[factor].astype(str)
    reference = str(reference)
    stats = runs.groupby(factor, sort=False)[list(metrics)].agg(["mean", "std"])
    if reference not in stats.index:
        raise KeyError(f"reference {reference!r} not in {list(stats.index)}")
    rows = []
    for setting in stats.index:
        if setting == reference:
            continue
        for m in metrics:
            delta = stats.loc[setting, (m, "mean")] - stats.loc[reference, (m, "mean")]
            noise = np.nanmax([stats.loc[setting, (m, "std")], stats.loc[reference, (m, "std")]])
            verdict = ("within seed noise" if abs(delta) <= noise
                       else "larger than seed noise (n=3, indicative)")
            rows.append({"setting": setting, "vs": reference, "metric": m.replace("val_", ""),
                         "difference": round(float(delta), 4), "seed_noise": round(float(noise), 4),
                         "verdict": verdict})
    return pd.DataFrame(rows)


def final_runs(log, variants=("B", "B_long", "C")):
    """Rows of the final (tag == 'final') runs, one per variant and seed."""
    studies = [FINAL_STUDIES[v] for v in variants]
    return log[log["study"].isin(studies)].copy()


def variant_summary(log):
    """Mean and std over seeds per variant (B, B_long, C), validation metrics only."""
    f = final_runs(log)
    g = f.groupby("variant")[METRICS].agg(["mean", "std"])
    out = pd.DataFrame({"variant": g.index, "seeds": f.groupby("variant").size().reindex(g.index).values})
    for m in METRICS:
        out[m.replace("val_", "")] = [pm(a, b) for a, b in zip(g[(m, "mean")], g[(m, "std")])]
    out["train_time_s"] = f.groupby("variant")["train_time_s"].mean().reindex(g.index).round(0).values
    out["trainable_params"] = f.groupby("variant")["trainable_params"].first().reindex(g.index).values
    return out.reset_index(drop=True), g


def paired_differences(log, a="C", b="B_long", metric="val_recall_PNEUMONIA"):
    """Per-seed difference a - b (same seed, same data order): is unfreezing the cause?"""
    f = final_runs(log)
    x = f[f["variant"] == a].set_index("seed")[metric]
    y = f[f["variant"] == b].set_index("seed")[metric]
    d = (x - y).dropna()
    return pd.DataFrame({"seed": d.index, f"{a} - {b}": d.round(4).values})


def select_final(means, rules, candidates=("B", "C")):
    """Choose the final variant from 3-seed MEANS on the validation set.

    B_long is a control, not a deliverable, so it is not a candidate.
    Uses the same rule as configs/selection.json: minimum recalls, then rank_by.
    """
    pool = means.loc[[v for v in candidates if v in means.index]]
    ok = pool[(pool[("val_recall_PNEUMONIA", "mean")] >= rules["min_recall_pneumonia"])
              & (pool[("val_recall_NORMAL", "mean")] >= rules["min_recall_normal"])]
    if ok.empty:
        raise ValueError(f"No candidate satisfies the selection rules {rules}")
    keys = [(k, "mean") for k in rules["rank_by"]]
    return ok.sort_values(keys, ascending=False).index[0]


def pick_seed_run(log, variant, rules):
    """The final run of `variant` with the best validation numbers (rule order)."""
    f = final_runs(log, (variant,))
    ok = f[(f["val_recall_PNEUMONIA"] >= rules["min_recall_pneumonia"])
           & (f["val_recall_NORMAL"] >= rules["min_recall_normal"])]
    if ok.empty:
        ok = f
    return ok.sort_values(rules["rank_by"], ascending=False).iloc[0]


def curve_diagnostics(curves_dir, log_rows):
    """Overfitting / underfitting read-out of the saved learning curves.

    Heuristics (stated in the report): accuracy gap = train_acc - val_acc at the best
    epoch; > 0.03 is called overfitting, train_acc < 0.90 underfitting. 'max jump' is the
    largest epoch-to-epoch rise of val_loss (noisy validation loss = unstable training).
    Train loss uses dropout and augmentation, so it can sit above the validation loss.
    """
    out = []
    for _, r in log_rows.iterrows():
        h = json.loads((Path(curves_dir) / f"{r['run_id']}.json").read_text())
        vl = np.array(h["val_loss"])
        best = int(np.argmin(vl))
        gap = h["accuracy"][best] - h["val_accuracy"][best]
        jump = float(np.max(np.diff(vl))) if len(vl) > 1 else 0.0
        verdict = ("underfitting" if h["accuracy"][best] < 0.90
                   else "overfitting" if gap > 0.03 else "good fit")
        out.append({"run_id": r["run_id"], "variant": r["variant"], "seed": r["seed"],
                    "epochs": len(vl), "best_epoch": best + 1,
                    "train_acc": round(h["accuracy"][best], 3), "val_acc": round(h["val_accuracy"][best], 3),
                    "acc_gap": round(gap, 3), "min_val_loss": round(float(vl[best]), 3),
                    "max_val_loss_jump": round(jump, 3), "verdict": verdict})
    return pd.DataFrame(out)


def aggregate_hand_counts(table):
    """Group the per-layer hand-count table into blocks for the report."""
    t = table.copy()

    def block(name):
        if name.startswith("block"):
            return name.split("_")[0]
        return name

    t["group"] = t["layer"].map(block)
    g = t.groupby("group", sort=False).agg(hand=("hand", "sum"), keras=("keras", "sum"),
                                           trainable=("trainable", "sum")).reset_index()
    g["match"] = g["hand"] == g["keras"]
    for c in ("hand", "keras", "trainable"):
        g[c] = g[c].map(lambda v: f"{int(v):,}")
    return g


def build_report_section(ctx):
    """Draft of the Model Architect part of the report (sections 4 to 6), as markdown.

    ctx keys: cfg (frozen config), summary (variant_summary table), effects (dict of
    study -> (summary table, effects table)), curves (diagnostics table), paired,
    hand_B, hand_C (aggregated), grad (dict first5/last5), baselines (DataFrame or None),
    final (dict: run_id, size_mb, ms_per_image, variant), tuning_lr (DataFrame or None).
    Numbers are filled from files, so every figure in the text is reproducible.
    """
    cfg, fin = ctx["cfg"], ctx["final"]
    L = []
    L.append("# Model Architect work package: draft for the report\n")
    L.append("## 4. Methodology: architectures with hand parameter counts\n")
    L.append(
        f"Models B and C reuse a VGG16 backbone pretrained on ImageNet. The grayscale X-ray "
        f"(224x224x1, values in [0, 1]) is rescaled to 0-255, repeated to three channels and passed "
        f"through VGG16's own `preprocess_input` inside the model, so training and inference cannot "
        f"disagree. The 7x7x512 feature map is reduced by global average pooling (512 values instead "
        f"of 25,088 with Flatten) and fed to a Dense({cfg['units']}) layer with {cfg['activation']} activation, "
        f"{'BatchNorm, ' if cfg['use_batchnorm'] else ''}Dropout({cfg['dropout']}) and a one-unit sigmoid "
        f"output trained with binary cross-entropy. Model B freezes the backbone; Model C unfreezes "
        f"block5 (BatchNorm layers stay frozen) and continues with a small learning rate "
        f"({float(cfg['lr_finetune']):.0e}). B_long is a control: same extra epochs and learning rate as C, "
        f"backbone still frozen, so the C vs B_long gap isolates the effect of unfreezing.\n")
    L.append("**Table A. Hand parameter counts vs `model.summary()` (Model B).** "
             "Formulas: Conv2D = (F x F x C_in + 1) x filters; Dense = inputs x units + units; "
             "BatchNorm = 4 x channels.\n")
    L.append(md_table(ctx["hand_B"]) + "\n")
    L.append("**Table B. Same check for Model C** (only the trainable column changes: block5 is unfrozen).\n")
    L.append(md_table(ctx["hand_C"]) + "\n")
    L.append(f"Manual training step (`tf.GradientTape`) on Model B: the mean loss of the first five steps "
             f"was {ctx['grad']['first5']:.4f} and of the last five {ctx['grad']['last5']:.4f}.\n")
    L.append("## 5. Experiments: ablation studies\n")
    L.append("Each study changes one factor from the reference configuration and runs three seeds "
             "(42, 123, 2026); values are validation mean ± std. Selection used the validation set only.\n")
    n = 0
    for study, (summary, effects) in ctx["effects"].items():
        n += 1
        label = ABLATIONS[study][1]
        L.append(f"**Table {chr(ord('B') + n)}. {label}.**\n")
        L.append(md_table(summary) + "\n")
        if effects is not None and len(effects):
            L.append(md_table(effects[["setting", "vs", "metric", "difference", "seed_noise", "verdict"]]) + "\n")
    if ctx.get("tuning_lr") is not None:
        L.append("**Fine-tuning learning rate (Model C, single seed).**\n")
        L.append(md_table(ctx["tuning_lr"]) + "\n")
    L.append("## 6. Results\n")
    L.append("**Frozen vs fine-tuned (3 seeds, validation set).**\n")
    L.append(md_table(ctx["summary"]) + "\n")
    L.append("Per-seed difference C - B_long in recall of PNEUMONIA:\n")
    L.append(md_table(ctx["paired"]) + "\n")
    L.append("**Learning-curve diagnostics of the final runs.** Heuristics: accuracy gap > 0.03 is "
             "overfitting; train accuracy < 0.90 is underfitting.\n")
    L.append(md_table(ctx["curves"]) + "\n")
    if ctx.get("baselines") is not None:
        L.append("**Models vs baselines (validation).**\n")
        L.append(md_table(ctx["baselines"]) + "\n")
    L.append(f"**Frozen final model:** variant {fin['variant']}, run {fin['run_id']}; "
             f"{fin['size_mb']:.1f} MB on disk without optimizer state, {fin['ms_per_image']:.1f} ms per image "
             f"(batch of one, reloaded from disk). Chosen on validation numbers only; the test set is "
             f"evaluated by the Evaluation Engineer.\n")
    L.append("## 8. Limitations (this work package)\n")
    L.append("- Ablations use three seeds; differences inside the seed noise are not evidence of an effect.\n"
             "- The in-memory split is stratified per image, not per patient; validation numbers may be optimistic "
             "(see the team note on patient-level splitting).\n"
             "- Only VGG16 was fine-tuned; ResNet-50 appears only as a backbone ablation.\n"
             "- Class threshold is 0.5; a screening deployment would tune it on validation for a recall target.\n"
             "- AI coding assistants: [state here where they were used].\n")
    return "\n".join(L)
