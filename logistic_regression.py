"""Task 4: Binary classification with Logistic Regression (Breast Cancer Wisconsin)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


# 1. Load data (target: 1 = malignant, 0 = benign)
df = pd.read_csv(ROOT / "data" / "breast_cancer.csv")
X, y = df.drop(columns="target"), df["target"]
print(f"Shape: {df.shape}, missing values: {df.isna().sum().sum()}")
print(f"Class counts:\n{y.value_counts()}\n")

# 2. Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 3. Standardize + fit. The pipeline fits the scaler on training data only (no leakage).
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]

# 4. Choose a threshold using cross-validation on the TRAINING set, not the test set.
#    Goal: highest precision while still catching at least 98% of malignant cases.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_proba = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
precision, recall, thresholds = precision_recall_curve(y_train, cv_proba)
ok = recall[:-1] >= 0.98
best_t = thresholds[ok][np.argmax(precision[:-1][ok])]


def evaluate(t):
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {"threshold": round(float(t), 3), "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred), "TN": tn, "FP": fp, "FN": fn, "TP": tp}


results = pd.DataFrame([evaluate(0.5), evaluate(best_t)], index=["default", "tuned"])
auc = roc_auc_score(y_test, proba)
print(results.round(4).T)
print(f"\nROC-AUC: {auc:.4f}\n")
print(classification_report(y_test, (proba >= 0.5).astype(int),
                            target_names=["benign", "malignant"]))
results.round(4).to_csv(OUT / "metrics.csv")

# 5. Plots
for name, t in [("default", 0.5), ("tuned", best_t)]:
    ConfusionMatrixDisplay.from_predictions(
        y_test, (proba >= t).astype(int), display_labels=["benign", "malignant"], cmap="Blues")
    plt.title(f"Confusion matrix (threshold = {t:.3f})")
    save(f"confusion_matrix_{name}.png")

fpr, tpr, _ = roc_curve(y_test, proba)
plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random guess")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate (recall)")
plt.title("ROC curve (test set)")
plt.legend()
save("roc_curve.png")

plt.plot(thresholds, precision[:-1], label="Precision")
plt.plot(thresholds, recall[:-1], label="Recall")
plt.axvline(best_t, color="red", ls="--", label=f"Chosen = {best_t:.3f}")
plt.axvline(0.5, color="gray", ls=":", label="Default = 0.5")
plt.xlabel("Threshold")
plt.title("Precision and recall vs threshold (training cross-validation)")
plt.legend()
save("threshold_tuning.png")

z = np.linspace(-10, 10, 300)
plt.plot(z, 1 / (1 + np.exp(-z)))
plt.axhline(0.5, color="gray", ls=":")
plt.axvline(0, color="gray", ls=":")
plt.xlabel("z = w·x + b")
plt.ylabel("sigmoid(z)")
plt.title("Sigmoid function")
save("sigmoid.png")

coef = pd.Series(model[-1].coef_[0], index=X.columns)
top = coef[coef.abs().sort_values(ascending=False).index[:10]][::-1]
top.plot.barh()
plt.xlabel("Coefficient (standardized features)")
plt.title("Top 10 features (positive = more likely malignant)")
save("feature_importance.png")
