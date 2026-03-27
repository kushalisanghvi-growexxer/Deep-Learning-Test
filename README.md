# Readmission-DL - City General Hospital

PyTorch deep learning pipeline for binary prediction of **30-day readmission** using 3,800 admissions (tabular healthcare data).

## Model description
- **Task:** binary classification (`readmitted_30d`)
- **Input type:** mixed tabular data (numeric + categorical + admission date)
- **Preprocessing:**
  - date parsing (`admission_date`) with engineered features: year/month/day-of-week
  - median imputation + standardization for numeric columns
  - most-frequent imputation + one-hot encoding for categorical columns
- **Model:** MLP in PyTorch (`64 -> 32 -> 1`) with ReLU, BatchNorm, Dropout(0.25)
- **Imbalance handling:** `BCEWithLogitsLoss(pos_weight=...)`
- **Selection strategy:** early stopping on validation AUROC + threshold tuning for positive-class F1

## Best metric achieved (validation split)
- **AUROC:** 0.9425
- **F1 (positive/readmitted class):** 0.6901
- **Precision (positive class):** 0.6622
- **Recall (positive class):** 0.7206
- **Threshold:** 0.73

## Repository structure

```text
readmission-dl/
├── data/
│   ├── train.csv
│   └── test.csv
├── notebooks/
│   └── solution.ipynb
├── src/
│   └── predict.py
├── DECISIONS.md
├── requirements.txt
└── README.md
```

## How to run

### 1) Install dependencies
```bash
pip install -r requirements.txt
```

### 2) Train and save artifacts
```bash
python src/predict.py --train
```

### 3) Run inference (artifacts must exist)
```bash
python src/predict.py --input data/test.csv --output predictions.csv
```

Output file columns:
- `patient_id`
- `readmission_probability`

## Viva defense notes (quick)
- Chose compact MLP over larger/deeper models for stability on small tabular dataset.
- Used `pos_weight` and threshold tuning to avoid majority-class bias.
- Kept preprocessing in serialized pipeline to guarantee train/inference consistency.

## Limitations
- Single random split (not k-fold) may slightly overestimate/underestimate performance.
- No calibration step (Platt/isotonic), so probabilities may be imperfectly calibrated.
- External validation on another hospital cohort is still required before clinical use.
