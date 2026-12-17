# Task 4: Classification with Logistic Regression

Binary classifier that predicts whether a breast tumour is **malignant (1)** or **benign (0)**.

**Tools:** Scikit-learn, Pandas, Matplotlib (plus NumPy)

## Dataset
Breast Cancer Wisconsin (Diagnostic): 569 samples, 30 numeric features, no missing values,
357 benign and 212 malignant. Exported from `sklearn.datasets.load_breast_cancer` to
`data/breast_cancer.csv`, with labels flipped so that malignant is the positive class.

## How to run
```bash
pip install -r requirements.txt
python logistic_regression.py
```

## Steps
1. Stratified 80/20 train/test split (`random_state=42`).
2. Standardized features with `StandardScaler`, fitted on training data only.
3. Fitted `LogisticRegression` (L2 regularization by default).
4. Evaluated with confusion matrix, precision, recall, F1 and ROC-AUC.
5. Tuned the threshold with 5-fold cross-validation on the training set.

## Results (test set, 114 samples)
| Metric | Threshold 0.5 | Threshold 0.207 |
|---|---|---|
| Accuracy | 0.965 | 0.965 |
| Precision | 0.975 | 0.932 |
| Recall | 0.929 | 0.976 |
| F1 | 0.951 | 0.953 |
| False negatives (missed cancers) | 3 | 1 |
| False positives (false alarms) | 1 | 3 |

**ROC-AUC: 0.996** (does not depend on the threshold)

Missing a cancer is worse than a false alarm, so the rule was: keep recall at or above 98% in
cross-validation, then take the best precision. This gave 0.207. On the test set it caught 2 more
cancers at the cost of 2 more false alarms. The test set is small, so these differences are only indicative.

| Default threshold | Tuned threshold |
|---|---|
| ![](outputs/confusion_matrix_default.png) | ![](outputs/confusion_matrix_tuned.png) |

![](outputs/roc_curve.png)
![](outputs/threshold_tuning.png)
![](outputs/feature_importance.png)

## Sigmoid function
The model computes a linear score `z = w·x + b`, then `sigmoid(z) = 1 / (1 + e^(-z))` squeezes it
into (0, 1), read as the probability of malignancy. At `z = 0` the probability is 0.5.
A threshold turns the probability into a class.

![](outputs/sigmoid.png)

## Interview questions

**1. How does logistic regression differ from linear regression?**
Linear regression predicts a continuous value and is usually fitted by least squares. Logistic
regression predicts a class probability by passing a linear score through the sigmoid, and is
fitted by maximizing likelihood (minimizing log loss). It is linear in the log-odds.

**2. What is the sigmoid function?**
`1 / (1 + e^(-z))`. An S-shaped curve mapping any real number to between 0 and 1.

**3. What is precision vs recall?**
Precision = TP / (TP + FP): of the predicted positives, how many are right.
Recall = TP / (TP + FN): of the actual positives, how many were found.
Raising the threshold usually raises precision and lowers recall.

**4. What is the ROC-AUC curve?**
The ROC curve plots true positive rate against false positive rate across all thresholds. AUC is
the area under it: the chance that a random positive is scored above a random negative.
0.5 is random guessing and 1.0 is perfect ranking.

**5. What is the confusion matrix?**
A table of actual vs predicted classes: true positives, true negatives, false positives and
false negatives.

**6. What happens if classes are imbalanced?**
The model can favour the majority class, and accuracy becomes misleading. Remedies: use precision,
recall, F1 or PR-AUC; set `class_weight="balanced"`; resample the training data (e.g. SMOTE);
move the threshold; and stratify the split.

**7. How do you choose the threshold?**
From the cost of each error type, using validation data rather than test data. Options include a
minimum recall or precision target, maximizing F1, Youden's J (TPR - FPR), or minimizing expected cost.

**8. Can logistic regression be used for multi-class problems?**
Yes. One-vs-Rest trains one binary classifier per class. Multinomial (softmax) regression models
all classes together, and is what scikit-learn's `LogisticRegression` does by default for
three or more classes with the `lbfgs` solver.
