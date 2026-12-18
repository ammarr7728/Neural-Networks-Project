# Role 3: Baseline & Analysis Engineer

Files: `notebooks/01_eda.ipynb`, `src/baselines.py`, `src/metadata_baseline.py`, `src/model_a.py`,
`src/compare.py`, `src/summarize_seeds.py`, `src/error_analysis.py`, `src/metrics.py`,
and `src/data_utils.py` (stand-in loader; to be merged with the Data Engineer's `src/data.py`).

## Data split and leakage prevention

- The dataset's **official TEST split is held out**; it is never merged into training.
- Official TRAIN + the 16-image official VALIDATION are combined, then split 85/15 stratified (seed 42): train 4425 / val 781 / test 624.
- Exact duplicate images are removed from the train/val pool; a train/val copy of an official test image is removed (test rows are kept).
- **Preprocessing (cache v3):** grayscale, center-crop to a square, resize to 128x128. `preprocess_image()` in `data_utils.py` is the single implementation; `predict.py` must call it. Cache file: `xray_128_official_test_v3_centercrop.npz` (v2 squashed non-square images and is rejected by `load_all`).
- Patient IDs are not available, so patient-level separation cannot be verified (limitation).

## Run (Google Colab)

From the project root:

```bash
pip install -r requirements.txt
python -m src.baselines                      # majority, logistic (+balanced), MLP (+balanced); validation only
python -m src.metadata_baseline              # width/height-only diagnostic baseline; validation only
python -m src.model_a --epochs 30 --seed 42 --run-id modelA_crop_s42 --save
python -m src.compare --split val
```

### Final test evaluation (once, after all choices are fixed)

```bash
python -m src.baselines --eval-test
python -m src.metadata_baseline --eval-test
for s in 42 43 44; do python -m src.model_a --epochs 30 --seed $s --eval-test --run-id modelA_crop_s$s; done
python -m src.summarize_seeds --runs modelA_crop_s42 modelA_crop_s43 modelA_crop_s44 --split test
python -m src.compare --split test --model-a-runs modelA_crop_s42 modelA_crop_s43 modelA_crop_s44
python -m src.error_analysis --run modelA_crop_s42     # diagnostics only, never for tuning
```

`--eval-test` prints both `VAL metrics` and `TEST metrics`; the test arrays are not touched otherwise.

## Metrics

Primary metric: **PNEUMONIA recall** (a missed case is the costly error in screening), always reported with NORMAL recall, precision, macro-F1, confusion matrix and ROC-AUC. Educational project, not a diagnostic tool.

## Model A parameter counts (hand calculation, checked against `model.count_params()` on every run)

| Layer | Output shape | Params |
|---|---|---:|
| Conv2D 3x3, 32 | 128x128x32 | 320 |
| MaxPool 2x2 | 64x64x32 | 0 |
| Conv2D 3x3, 64 | 64x64x64 | 18,496 |
| MaxPool 2x2 | 32x32x64 | 0 |
| Conv2D 3x3, 128 | 32x32x128 | 73,856 |
| MaxPool 2x2 | 16x16x128 | 0 |
| GlobalAveragePooling | 128 | 0 |
| Dense 64 ReLU | 64 | 8,256 |
| Dropout 0.5 | 64 | 0 |
| Dense 1 sigmoid | 1 | 65 |
| **Total** | | **100,993** |

Design: 3x3 kernels with `same` padding, ReLU, 2x2 max-pooling, filters 32-64-128, global average pooling (small parameter count), sigmoid + binary cross-entropy, Dropout 0.5, early stopping on validation loss (patience 5, best weights restored), balanced class weights by default.

## Results

All numbers come from `results/*.json` in this repository (final runs: Model A seeds 42/43/44, cache v3, 30 epochs max, run on CPU because no GPU was available; baselines are single runs). Reproduce with the commands above.

### Test set (official, 624 images), mean over 3 seeds for Model A

| Model | Params | Acc | Recall PNEU | Recall NORM | Prec PNEU | Macro-F1 | AUC |
|---|---|---|---|---|---|---|---|
| Majority class | 0 | 0.625 | 1.000 | 0.000 | 0.625 | 0.385 | n/a |
| Logistic regression | 1,025 | 0.761 | 0.982 | 0.393 | 0.730 | 0.695 | 0.835 |
| Logistic regression (balanced) | 1,025 | 0.760 | 0.972 | 0.406 | 0.732 | 0.697 | 0.835 |
| MLP, 1 hidden layer | 262,273 | 0.740 | 0.985 | 0.333 | 0.711 | 0.658 | 0.827 |
| MLP, 1 hidden layer (balanced) | 262,273 | 0.769 | 0.931 | 0.500 | 0.756 | 0.727 | 0.831 |
| Metadata only (width/height, no pixels) | 0 | 0.804 | 0.954 | 0.556 | 0.782 | 0.770 | 0.896 |
| **Model A (mean of 3 seeds)** | 100,993 | 0.778 | 0.956 | 0.480 | 0.755 | 0.729 | 0.883 |

Model A test, mean ± std over seeds 42/43/44: accuracy 0.778 ± 0.006, recall PNEUMONIA 0.956 ± 0.042, recall NORMAL 0.480 ± 0.082, macro-F1 0.729 ± 0.021, AUC 0.883 ± 0.014 (`results/seeds_test.md`).

### Validation set (781 images)

| Model | Acc | Recall PNEU | Recall NORM | Macro-F1 | AUC |
|---|---|---|---|---|---|
| Majority class | 0.741 | 1.000 | 0.000 | 0.426 | n/a |
| Logistic regression | 0.950 | 0.960 | 0.921 | 0.936 | 0.989 |
| Logistic regression (balanced) | 0.948 | 0.953 | 0.931 | 0.933 | 0.989 |
| MLP, 1 hidden layer | 0.953 | 0.969 | 0.906 | 0.938 | 0.994 |
| MLP, 1 hidden layer (balanced) | 0.931 | 0.912 | 0.985 | 0.916 | 0.993 |
| Metadata only | 0.857 | 0.886 | 0.772 | 0.819 | 0.921 |
| **Model A (mean of 3 seeds)** | 0.926 | 0.920 | 0.944 | 0.910 | 0.972 |

Model A val, mean ± std: accuracy 0.926 ± 0.045, recall PNEUMONIA 0.920 ± 0.058, recall NORMAL 0.944 ± 0.008, AUC 0.972 ± 0.023 (`results/seeds_val.md`). Per seed val accuracy: 0.875 / 0.954 / 0.950.

### Preliminary experiment (not reproducible from this repository)

Before the final runs, an earlier version of the pipeline that squashed images to a square (cache v2, code since removed) gave Model A test accuracy 0.731 ± 0.036 and recall NORMAL 0.368 ± 0.159 (3 seeds), versus 0.784 ± 0.015 and 0.497 ± 0.048 with the center-crop in an earlier session. The final runs above (0.778 ± 0.006, 0.480 ± 0.082) agree with the crop session within noise. With 3 seeds the crop benefit is **not statistically established**; report it as a consistent direction only.

### Learning curves (`experiments/modelA_crop_s4x_curves.png`)

- **Seed 42** stopped at epoch 11 (best epoch 6): validation loss is noisy (0.29 to 0.52) and with patience 5 early stopping fired while training loss was still high (0.32). This run is **under-trained**, and it explains most of the validation variance (val accuracy 0.875 vs about 0.95 for the other seeds).
- **Seed 44** ran all 30 epochs (best epoch 27) with train and validation loss still decreasing: the epoch cap, not overfitting, limited it. Validation loss is below training loss because the training loss is class-weighted and computed with Dropout active, and because validation is drawn from the same pool as training.
- Overall: **underfitting / premature stopping, not overfitting.** Validation recall oscillates strongly from epoch to epoch (e.g. 0.73 to 0.95), so selecting the best epoch on validation loss is noisy. Longer training or a larger patience are the obvious next steps (Role 5's tuning studies); we did not change them after seeing the test results.

## Findings

1. **Large validation-to-test gap for every model.** Accuracy is about 0.93-0.95 on validation but 0.74-0.80 on the official test set, and NORMAL recall collapses (0.33-0.56). Because the simplest baselines fall as much as the CNN, the gap comes from the data (shift between the train/val pool and the official test split; no patient IDs, so val is probably optimistic), not from the architecture.
2. **No clear advantage of the CNN.** On validation the pixel baselines (logistic 0.950, MLP 0.953 accuracy) are above Model A (0.926 ± 0.045). On test Model A is modestly ahead of the pixel baselines (accuracy 0.778 vs 0.740-0.769, AUC 0.883 vs 0.827-0.835), but the differences are small compared with seed variation.
3. **A model that never sees the image does as well or better on test.** Using only the original width and height (gradient boosting, train-only fit), accuracy is 0.804, macro-F1 0.770, AUC 0.896 on test (val: 0.857 / 0.819 / 0.921). That is higher than the CNN's test accuracy and comparable in AUC. This points to an acquisition shortcut: image geometry is associated with the label, and probably stronger in the official test split. Median aspect ratio differs by class (train: 1.22 NORMAL vs 1.49 PNEUMONIA).
4. **Errors follow the aspect ratio.** After the center-crop, the false-positive rate on NORMAL test images (seed 42) is 0.15 / 0.37 / 0.76 for narrow / mid / wide tertiles. A previous training run of the same seed gave 0.37 / 0.54 / 0.76, so the narrow and mid values change between retrains and only the monotonic trend (wide is worst) is robust. Center-cropping removes the distortion but not the source cue.
5. **Error profile (seed 42, test):** 100 false positives vs 36 false negatives; 37 of the false positives have p > 0.9 and 19 have 0.5 <= p < 0.7. NORMAL -> PNEUMONIA is the dominant confusion. Error sample inspection (20 random errors) is in `results/error_samples_modelA_crop_s42.png` and described in the report; categories are visual only, with no clinical judgement.

## Test-set discipline log (be explicit in the report)

- During development, Model A v2 (squashed images) seed 42 was evaluated on test ad hoc in a notebook before the `--eval-test` workflow existed; seeds 43/44 (v2) were then evaluated once each for a before/after comparison (preliminary, see Results).
- The center-crop fix was chosen **after a test-informed diagnosis** (false-positive analysis by aspect ratio on the test set). It was then tested once per seed (3 seeds), and the final runs in this repository were re-trained from scratch in a fresh session. The improvement estimate is therefore optimistic. Nothing else was tuned on the test set; further ideas are future work (CLAHE / per-image normalisation, stronger augmentation, excluding extreme aspect ratios, domain adaptation).
- `experiments/experiment_log.csv` contains validation metrics only. From the v3 code on, `train_loss` is logged at the best (restored) epoch; earlier rows used the last epoch.

## Known limitations

- Single dataset, no patient IDs, pediatric X-rays only; the model is not a diagnostic tool.
- Center-cropping removes the sides of very wide images (aspect > 2.5), which are mostly PNEUMONIA in the training pool.
- Final runs used CPU (no GPU was available in the session): 2,110-5,638 s per run in `experiments/experiment_log.csv`. In an earlier T4 session an epoch took about 3 s (a full 30-epoch run in about 2 minutes); that timing is not in the committed log.
- Early stopping (patience 5 on validation loss) stopped seed 42 prematurely; patience and epoch budget were not tuned.
- `requirements.txt` lists the versions of the Colab environment used for the final runs.
