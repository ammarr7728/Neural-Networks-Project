# Final Model Evaluation

## 1. Project Overview

This project focuses on binary classification of chest X-ray images into two classes:

- NORMAL
- PNEUMONIA

The primary objective is to detect Pneumonia cases accurately.

## 2. Final Model Selection

After training the CNN model using three different random seeds, Seed 123 was selected based on its validation performance.

**Selected Model:** `models/best_model_seed_123.keras`

**Selected Seed:** 123

**Selected Threshold:** 0.20

The threshold was selected based on validation-set analysis to prioritize Pneumonia Recall.

## 3. Test Dataset

The final test dataset contains 586 images:

| Class | Number of Images |
|---|---:|
| NORMAL | 154 |
| PNEUMONIA | 432 |
| **Total** | **586** |

## 4. Final Test Results

The selected model was evaluated on the test dataset using a threshold of 0.20.

| Metric | Result |
|---|---:|
| Accuracy | 81.91% |
| Precision | 87.91% |
| Pneumonia Recall | 87.50% |
| F1-score | 87.70% |
| AUC | 89.21% |
| Specificity | 66.23% |

**Primary Metric: Pneumonia Recall = 87.50%**

## 5. Confusion Matrix

| Actual / Predicted | NORMAL | PNEUMONIA |
|---|---:|---:|
| NORMAL | 102 | 52 |
| PNEUMONIA | 54 | 378 |

### Interpretation

- 378 Pneumonia cases were correctly classified.
- 54 Pneumonia cases were incorrectly classified as NORMAL.
- 102 NORMAL cases were correctly classified.
- 52 NORMAL cases were incorrectly classified as PNEUMONIA.

## 6. Threshold Comparison

Two thresholds were compared on the test dataset:

| Metric | Threshold 0.50 | Threshold 0.20 |
|---|---:|---:|
| Accuracy | 74.57% | 81.91% |
| Precision | 98.63% | 87.91% |
| Pneumonia Recall | 66.44% | 87.50% |
| F1-score | 79.39% | 87.70% |
| AUC | 89.21% | 89.21% |
| Specificity | 97.40% | 66.23% |

Threshold 0.20 achieved higher Pneumonia Recall, which is consistent with the project's primary metric.

The operating threshold was selected using validation-set analysis. The test results are reported for evaluation and are not used for further threshold tuning.

## 7. Conclusion

The final CNN model achieved:

- 81.91% test accuracy.
- 87.50% Pneumonia Recall.
- 87.70% F1-score.
- 89.21% AUC.

The model detected most Pneumonia cases in the test dataset. However, its specificity was 66.23%, meaning that some NORMAL cases were incorrectly classified as PNEUMONIA.

Therefore, the model demonstrates promising classification performance, but it is an academic research model and must not be used as a standalone clinical diagnostic tool.

## 8. Reproducibility

The experiments used the following random seeds:

- 42
- 123
- 2026

The selected model was trained using Seed 123.

**Final model:** `models/best_model_seed_123.keras`

**Evaluation files:**
- `experiments/test_evaluation_seed_123.csv`
- `experiments/test_confusion_matrix_seed_123.csv`
- `experiments/seed_comparison.csv`
