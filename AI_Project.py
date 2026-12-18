import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np

print("scikit-learn version:", sklearn.__version__)

# 1. Load dataset and apply stratified 80/20 train/test split
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Shape =",X.shape)

# 2. Baseline Model
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
y_pred_base = baseline.predict(X_test)

# 3. Ordinary Case: Properly Scaled Pipeline
knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
knn_scaled.fit(X_train, y_train)
y_pred_scaled = knn_scaled.predict(X_test)

# 4. Failure Case: Unscaled k-NN with a high-magnitude noisy feature
rng = np.random.default_rng(42)
X_train_noisy = np.column_stack([X_train, rng.normal(0, 1e5, size=len(X_train))])
X_test_noisy = np.column_stack([X_test, rng.normal(0, 1e5, size=len(X_test))])

knn_unscaled_noisy = KNeighborsClassifier(n_neighbors=5)
knn_unscaled_noisy.fit(X_train_noisy, y_train)
y_pred_fail = knn_unscaled_noisy.predict(X_test_noisy)

# 5. Mitigation Check: Scaled Pipeline on the same noisy dataset
knn_scaled_noisy = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
knn_scaled_noisy.fit(X_train_noisy, y_train)
y_pred_mitigated = knn_scaled_noisy.predict(X_test_noisy)

for name, preds in [
    ("Baseline (DummyClassifier)", y_pred_base),
    ("Ordinary Case (Scaled k-NN Pipeline)", y_pred_scaled),
    ("Failure Case (Unscaled k-NN + Scale Distortion)", y_pred_fail),
    ("Mitigation Check (Scaled k-NN + Scale Distortion)", y_pred_mitigated),
]:
    print(f"\n--- {name} ---")
    print(f"Accuracy:           {accuracy_score(y_test, preds):.4f}")
    print(f"Macro F1:           {f1_score(y_test, preds, average='macro'):.4f}")
    print(f"Malignant Recall:   {recall_score(y_test, preds, pos_label=0):.4f}")
    print(f"Malignant Precision:{precision_score(y_test, preds, pos_label=0, zero_division=0):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))