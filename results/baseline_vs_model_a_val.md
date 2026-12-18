| Model | Params | Acc | Recall PNEU | Recall NORM | Prec PNEU | Macro-F1 | AUC |
|---|---|---|---|---|---|---|---|
| logistic_regression | 1,025 | 0.950 | 0.960 | 0.921 | 0.972 | 0.936 | 0.989 |
| logistic_regression_balanced | 1,025 | 0.948 | 0.953 | 0.931 | 0.975 | 0.933 | 0.989 |
| majority_class | 0 | 0.741 | 1.000 | 0.000 | 0.741 | 0.426 | nan |
| metadata_only | 0 | 0.857 | 0.886 | 0.772 | 0.918 | 0.819 | 0.921 |
| mlp_1hidden | 262,273 | 0.953 | 0.969 | 0.906 | 0.967 | 0.938 | 0.994 |
| mlp_1hidden_balanced | 262,273 | 0.931 | 0.912 | 0.985 | 0.994 | 0.916 | 0.993 |
| Model A (mean of 3 seeds) | 100,993 | 0.926 | 0.920 | 0.944 | 0.979 | 0.910 | 0.972 |
