| Model | Params | Acc | Recall PNEU | Recall NORM | Prec PNEU | Macro-F1 | AUC |
|---|---|---|---|---|---|---|---|
| logistic_regression | 1,025 | 0.761 | 0.982 | 0.393 | 0.730 | 0.695 | 0.835 |
| logistic_regression_balanced | 1,025 | 0.760 | 0.972 | 0.406 | 0.732 | 0.697 | 0.835 |
| majority_class | 0 | 0.625 | 1.000 | 0.000 | 0.625 | 0.385 | nan |
| metadata_only | 0 | 0.804 | 0.954 | 0.556 | 0.782 | 0.770 | 0.896 |
| mlp_1hidden | 262,273 | 0.740 | 0.985 | 0.333 | 0.711 | 0.658 | 0.827 |
| mlp_1hidden_balanced | 262,273 | 0.769 | 0.931 | 0.500 | 0.756 | 0.727 | 0.831 |
| Model A (mean of 3 seeds) | 100,993 | 0.778 | 0.956 | 0.480 | 0.755 | 0.729 | 0.883 |
