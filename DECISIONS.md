# Decision log

## Decision 1: Data cleaning strategy
**What I did:**
I used a conservative cleaning strategy: keep all rows, parse mixed-format `admission_date`, engineer three date features (`admission_year`, `admission_month`, `admission_dayofweek`), and impute missing values inside a `ColumnTransformer` pipeline (median for numeric, most-frequent for categorical).

**Why I did it:**
With only ~3,800 rows, dropping records would waste signal and increase variance. Mixed date formats were present in both train and test, so explicit parsing and robust imputation were safer for deployment than manual row filtering. Embedding imputation in the pipeline guarantees train/test consistency during inference.

**What I considered and rejected:**
I considered dropping rows with nulls and dropping `admission_date` entirely. I rejected both because they either remove too much data or throw away potentially useful temporal information.
I used a single validation split for efficiency, as training deep learning models multiple times would be computationally expensive. However, I acknowledge that k-fold cross-validation would provide a more robust performance estimate
**What would happen if I was wrong here:**
If date features are mostly noise, they could slightly hurt generalization. If imputation hides real missingness patterns, calibration may degrade.

---

## Decision 2: Model architecture and handling class imbalance
**What I did:**
I selected a compact MLP for tabular data: two hidden layers (64, 32), ReLU, batch norm, and dropout 0.25. I used `BCEWithLogitsLoss` with `pos_weight` computed from training labels to counter class imbalance.

**Why I did it:**
The dataset is moderate-sized, with mixed structured features after one-hot encoding. A small MLP is expressive enough while remaining stable and easy to defend in viva. Class imbalance is typical in readmission prediction, so weighting positives helps avoid a trivial majority-class solution.

**What I considered and rejected:**
I considered deeper networks and unweighted loss. Deeper models increased overfitting risk without clear need; unweighted loss can produce higher accuracy but poor minority-class recall.

**What would happen if I was wrong here:**
If the architecture is too simple, AUROC ceiling is lower. If weighting is too strong, precision could drop and increase false positives.

---

## Decision 3: Evaluation metric and threshold selection
**What I did:**
I used AUROC as the model-selection metric (early stopping on validation AUROC), then tuned the classification threshold on validation data to maximize F1 for the positive class.

**Why I did it:**
AUROC is threshold-independent and robust for early model comparison. Operationally, binary output still needs a threshold, and F1 gives a defensible balance between precision and recall for readmission alerting where both missed cases and alarm fatigue matter.

**What I considered and rejected:**
I considered optimizing only accuracy and using fixed threshold 0.5. I rejected this because accuracy can look strong under imbalance while positive-class performance remains weak.

**What would happen if I was wrong here:**
If business priorities favor recall over precision (or vice versa), F1-optimal threshold may be suboptimal for deployment policy.
