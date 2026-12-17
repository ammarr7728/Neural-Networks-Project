# Model Architect work package (role 4)

Owner: **Jana Hassan** (role 4, Model Architect). Models B and C (VGG16 transfer learning), hand parameter counts,
regularization, the manual `tf.GradientTape` step, architecture and regularization ablations,
and the frozen final model that is handed to the Evaluation Engineer.

## What is where

| File | Purpose |
|---|---|
| `src/models_transfer.py` | Model B (frozen VGG16 + new head) and Model C (block5 unfrozen). Preprocessing is inside the model. |
| `src/hand_counts.py` | Layer shapes and parameter counts computed from the formulas, without Keras (no TensorFlow needed). |
| `src/param_count.py` | Checks the hand counts against `model.summary()`, layer by layer; writes the report tables. |
| `src/experiment_log.py` | Architect's experiment table (CSV, written to `experiments/architect/`; `src/merge_logs` can merge it with the team log): read, append, config hash (identical configs are never re-run), model selection, seed summary. |
| `src/architect_train.py` | Runner for Models B/C (the team's `src/train.py` is the custom-CNN runner of role 1). One run, one-factor sweeps, 3-seed sweeps, final runs (B, C, B_long), manual `GradientTape` step, inference timing. |
| `src/milestone4.py` | Ablation tables with mean ± std, effect-vs-noise verdicts, frozen-vs-fine-tuned summary, final-model selection, report draft. |
| `configs/*.json` | One file per experiment; `selection.json` is the validation-only selection rule. |
| `notebooks/model_architect_experiments.ipynb` | Runs the work package on Colab and presents the results; all logic is imported from `src/`. |
| `tests/` | Unit tests (no TensorFlow needed): `python -m pytest tests -q` |

## Run it (Colab, T4 GPU)

1. Open `notebooks/model_architect_experiments.ipynb` in Colab and check the configuration cell
   (branch, dataset folder, manifest, run name, your name).
2. Run the cells in order. Training runs are logged to `experiment_log.csv` on Drive.
3. The last cells freeze the final model on **validation data only** and write a hand-over zip.

The data is the team's frozen patient-level split, `experiments/split_manifest_seed_42.csv`
(train 4639 / validation 599 / test 586 images). This work package never opens the test images.

Command-line alternative (one configuration at a time):

```bash
python -m src.architect_train --config configs/model_b.json --dataset-dir <chest_xray_clean/all> --author "<your name>"
python -m src.architect_train --config configs/ablation_dropout.json --dataset-dir <chest_xray_clean/all> --author "<your name>" --seeds 3
python -m src.param_count          # hand counts vs model.summary()
python -m pytest tests -q          # unit tests (no TensorFlow needed)
```

## Rules this work package follows

- Models are selected on the validation set only; the test set is used once, by `evaluate.py`.
- Every run is logged; the same configuration is never trained twice (config hash).
- If the data split changes, **use a new run name / output folder**: the config hash does not include the split,
  so old results would be silently reused.
- Saved models carry no optimizer state (about half the file size).
- Pretrained weights: VGG16 and ResNet-50, ImageNet (Keras Applications).
