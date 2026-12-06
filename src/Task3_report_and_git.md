# Task 3 hand-off: report section + Git workflow (Shada, Experimentation Engineer)

## A. Report section (paste into "5. Experiments", then fill the [brackets] from the result CSVs)

### 5.x Hyperparameter studies

**Setup.** All studies use Model B (frozen VGG16 base, new classifier head) and change one factor at a time from the reference configuration: learning rate 1e-3, batch size 32, Adam, dropout 0.5, ReLU, 256 units, He-normal initialization, augmentation and class weights on, seed 42, early stopping on validation loss (patience 3). Every run is logged in one experiment table (run ID, date, author, model, hyperparameters, seed, training time, parameters, training/validation metrics). Selection uses validation metrics only: Pneumonia recall >= 0.95 and Normal recall >= 0.5, then Macro-F1, with AUC as tie-breaker. The test set was not used.

**Table X. Learning-rate, batch-size and optimizer studies (validation).** [paste shada_experimentation_results.csv: run_id, factor, value, Pneumonia recall, Normal recall, Macro-F1, AUC, best epoch, time]

**Learning rate.** [Best value: ___ (Pneumonia recall ___, Macro-F1 ___). 1e-4: ___ (e.g., slower, best epoch ___). 1e-2: ___ (e.g., unstable validation loss / lower recall).]

**Batch size.** [Best value: ___. Effect on training time (___ s to ___ s) and on the smoothness of the validation curve: ___.]

**Optimizer.** [Best: ___. SGD without momentum: ___; with momentum: ___; Adam: ___. Fairness check at lr = 1e-2 for SGD variants: ___.]

**Learning curves.** [Fig. Y shows training vs validation loss and accuracy of the best run of each study. From shada_curve_summary.csv: best epoch ___ of ___ epochs, train/validation loss gap ___ -> overfitting / underfitting / well fitted because ___.]

**Reliability.** [Seed-noise check (3 seeds, reference configuration): mean +- std of Pneumonia recall = ___ +- ___, Macro-F1 = ___ +- ___. Differences smaller than this are not conclusive: ___ of the ___ comparisons exceed it.] All studies otherwise use a single seed (42).

**Limitation.** The train/validation split is stratified but not grouped by patient (no patient ID in the dataset version used), so validation scores may be optimistic.

### Contribution table row (Section 9)

| Member | Work package | Files | Experiments run |
| --- | --- | --- | --- |
| Shada | Hyperparameter tuning and experiment tracking | src/plots.py, src/merge_logs.py, configs/study_learning_rate.json, configs/study_batch_size.json, configs/study_optimizer.json, notebooks/03_tuning_studies.ipynb | Learning-rate (3), batch-size (3), optimizer (3) studies on Model B (7 unique trainings), seed-noise check (3 seeds), [optional: combined run, SGD at lr = 1e-2] |

## B. Git workflow (spec: own account, feature branch, PR reviewed by someone else)

```bash
git checkout main && git pull
git checkout -b feature/experimentation-studies

# copy your files into the repo, then:
git add src/plots.py src/merge_logs.py configs/study_*.json
git commit -m "Add learning-curve plots and study configs for LR, batch size, optimizer"

git add notebooks/03_tuning_studies.ipynb
git commit -m "Add notebook running the LR, batch-size and optimizer studies"

git add experiments/experiment_log.csv experiments/curves experiments/ablations experiments/experimentation_engineer
git commit -m "Add experiment log, curves and result tables for the tuning studies"

git add report/   # only if you edited your report section
git commit -m "Write hyperparameter studies section"

git push -u origin feature/experimentation-studies
```

Then open a Pull Request into `main` and ask a different team member to review and merge (do not merge your own PR).

**PR description (copy):**
> Adds the Experimentation Engineer work package: one-factor-at-a-time studies for learning rate (1e-4/1e-3/1e-2), batch size (16/32/64) and optimizer (SGD/SGD+momentum/Adam) on Model B; learning-curve plots with an over/under-fitting summary; a seed-noise check; and a script that merges my log into the team experiment table. Selection uses validation metrics only (configs/selection.json). Results: experiments/experimentation_engineer/*.csv. How to reproduce: `python -m src.train --config configs/study_learning_rate.json` (same for study_batch_size.json and study_optimizer.json).

Tips: commit in small steps over several days (a one-commit upload loses code-quality marks), keep docstrings on every function, and no hard-coded Drive paths inside `src/`.
