# scikit-learn-project

## Expected Output

Evaluated on the **Breast Cancer Wisconsin (Diagnostic)** dataset (`569` samples, `30` features) using an 80/20 stratified train/test split (`455` train, `114` test: `42` malignant / class `0`, `72` benign / class `1`, `random_state=42`).

### Summary

| Model / Experiment | Accuracy | Macro F1 | Malignant Recall (Class 0) | Malignant Precision (Class 0) |
| --- | :---: | :---: | :---: | :---: |
| **Baseline (`DummyClassifier`)** | 63.16% | 0.3871 | 0.00% | — |
| **Ordinary Case (Scaled k-NN Pipeline)** | 95.61% | 0.9526 | 92.86% | 95.12% |
| **Failure Case (Unscaled k-NN + $10^5$ Noise)** | 61.40% | 0.5534 | 33.33% | — |
| **Mitigation Check (Scaled k-NN + $10^5$ Noise)** | 94.74% | — | 92.86% | — |

### Detailed Results

#### 1. Baseline (`DummyClassifier`, `strategy="most_frequent"`)
- **Accuracy:** `63.16%`
- **Macro F1:** `0.3871`
- **Malignant Recall:** `0.00%`
- **Confusion Matrix:**
  ```text
  [[ 0 42]
   [ 0 72]]
  ```
  Predicts all 114 test samples as benign (`0` of `42` malignant cases detected).

#### 2. Ordinary Case (`StandardScaler` + `KNeighborsClassifier(n_neighbors=5)` Pipeline)
- **Accuracy:** `95.61%`
- **Macro F1:** `0.9526`
- **Malignant Recall:** `92.86%`
- **Malignant Precision:** `95.12%`
- **Confusion Matrix:**
  ```text
  [[39  3]
   [ 2 70]]
  ```
  Correctly identifies `39/42` malignant cases and `70/72` benign cases.

#### 3. Failure Case (Unscaled `KNeighborsClassifier(n_neighbors=5)` + 31st Gaussian Noise Feature at Scale $10^5$)
- **Accuracy:** `61.40%`
- **Macro F1:** `0.5534`
- **Malignant Recall:** `33.33%`
- **Confusion Matrix:**
  ```text
  [[14 28]
   [16 56]]
  ```
  Drops below the baseline accuracy and misses `28/42` malignant cases due to the unscaled noise feature dominating Euclidean distance.

#### 4. Mitigation Check (Scaled k-NN Pipeline on the Same Noisy Dataset)
- **Accuracy:** `94.74%`
- **Malignant Recall:** `92.86%` (`39/42` malignant cases detected)

