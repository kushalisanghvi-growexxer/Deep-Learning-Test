from __future__ import annotations

import argparse
import random
import json
from pathlib import Path

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import joblib
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
TARGET_COL = "readmitted_30d"
ID_COL = "patient_id"
DATE_COL = "admission_date"

NUMERIC_COLS = [
    "age",
    "length_of_stay_days",
    "charlson_comorbidity_index",
    "prior_admissions_1yr",
    "n_medications_discharge",
    "glucose_level_mgdl",
    "blood_pressure_systolic",
    "sodium_meql",
    "creatinine_mgdl",
    "haemoglobin_gdl",
]

CATEGORICAL_COLS = [
    "gender",
    "admission_type",
    "discharge_destination",
    "discharge_day_of_week",
    "insurance_type",
]

ENGINEERED_NUMERIC_COLS = ["admission_year", "admission_month", "admission_dayofweek"]


@dataclass
class DatasetParts:
    features: pd.DataFrame
    target: pd.Series | None
    ids: pd.Series


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse `admission_date` and create engineered date features."""
    out = df.copy()
    parsed = pd.to_datetime(out[DATE_COL], errors="coerce", format="mixed")
    out["admission_year"] = parsed.dt.year.astype("float64")
    out["admission_month"] = parsed.dt.month.astype("float64")
    out["admission_dayofweek"] = parsed.dt.dayofweek.astype("float64")
    return out


def split_dataset(df: pd.DataFrame, has_target: bool = True) -> DatasetParts:
    """Split raw input dataframe into model-ready features and ids."""
    df = parse_dates(df)
    target = df[TARGET_COL] if has_target else None
    cols = NUMERIC_COLS + ENGINEERED_NUMERIC_COLS + CATEGORICAL_COLS
    features = df[cols]
    ids = df[ID_COL]
    return DatasetParts(features=features, target=target, ids=ids)


def to_tensor_features(x: np.ndarray) -> torch.Tensor:
    """Convert (possibly sparse) transformed features into a float tensor."""
    if not isinstance(x, np.ndarray):
        x = x.toarray()
    return torch.tensor(x, dtype=torch.float32)


class ReadmissionMLP(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dims: Tuple[int, int] = (64, 32), dropout: float = 0.25
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def build_preprocessor() -> ColumnTransformer:
    """Fit/transform pipeline for numeric + categorical columns."""
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLS + ENGINEERED_NUMERIC_COLS),
            ("cat", categorical_pipeline, CATEGORICAL_COLS),
        ]
    )


def train_main(
    train_csv: Path | None = None,
    artifacts_dir: Path | None = None,
    *,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 1e-3,
    val_size: float = 0.2,
    seed: int = 42,
    hidden_dims: Tuple[int, int] = (64, 32),
    dropout: float = 0.25,
    patience: int = 5,
) -> None:
    """
    Train a small MLP and save artifacts used by `predict()`.

    Keeps the project constraint: only one python file lives in `src/`.
    """
    root = Path(__file__).resolve().parents[1]
    train_csv = train_csv or (root / "data" / "train.csv")
    artifacts_dir = artifacts_dir or (root / "src" / "artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Reproducibility: make splits and training initialization deterministic.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    df = pd.read_csv(train_csv)
    parts = split_dataset(df, has_target=True)

    # Stratified split for stable AUC/F1 on imbalanced labels.
    x_train_df, x_val_df, y_train, y_val = train_test_split(
        parts.features,
        parts.target,
        test_size=val_size,
        random_state=seed,
        stratify=parts.target,
    )

    preprocessor = build_preprocessor()
    x_train = preprocessor.fit_transform(x_train_df)
    x_val = preprocessor.transform(x_val_df)

    x_train_tensor = to_tensor_features(x_train)
    x_val_tensor = to_tensor_features(x_val)
    y_train_tensor = torch.tensor(y_train.to_numpy(), dtype=torch.float32).view(-1, 1)
    y_val_tensor = torch.tensor(y_val.to_numpy(), dtype=torch.float32).view(-1, 1)

    input_dim = x_train_tensor.shape[1]
    model = ReadmissionMLP(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout)

    # Class imbalance handling.
    pos_count = float(y_train_tensor.sum().item())
    neg_count = float(y_train_tensor.numel() - pos_count)
    pos_weight = torch.tensor([neg_count / max(pos_count, 1e-6)], dtype=torch.float32)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_ds = TensorDataset(x_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    best_auc = -1.0
    best_state = None
    epochs_without_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val_tensor)
            val_probs = torch.sigmoid(val_logits).cpu().numpy().reshape(-1)
            val_auc = float(roc_auc_score(y_val_tensor.cpu().numpy().reshape(-1), val_probs))

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        if epochs_without_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final metrics on the validation split using the best model.
    model.eval()
    with torch.no_grad():
        val_logits = model(x_val_tensor)
        val_probs = torch.sigmoid(val_logits).cpu().numpy().reshape(-1)

    y_true = y_val_tensor.cpu().numpy().reshape(-1).astype(int)

    # Threshold tuning: maximize positive-class F1.
    thresholds = np.linspace(0.0, 1.0, 101)
    best_threshold = 0.5
    best_f1 = -1.0
    best_precision = 0.0
    best_recall = 0.0

    for t in thresholds:
        y_pred = (val_probs >= t).astype(int)
        f1 = float(f1_score(y_true, y_pred, pos_label=1))
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(t)
            best_precision = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
            best_recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))

    # Keep AUROC consistent with the best epoch tracked during training.
    # (We still recompute threshold-based metrics from the best_state model.)

    checkpoint = {
        "input_dim": input_dim,
        "hidden_dims": tuple(hidden_dims),
        "dropout": float(dropout),
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, artifacts_dir / "model.pt")
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")

    metadata = {
        "target_col": TARGET_COL,
        "id_col": ID_COL,
        "date_col": DATE_COL,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "engineered_numeric_cols": ENGINEERED_NUMERIC_COLS,
        "best_val_auc": best_auc,
        "threshold": best_threshold,
        "best_val_f1": best_f1,
        "best_val_precision": best_precision,
        "best_val_recall": best_recall,
        "hidden_dims": tuple(hidden_dims),
        "dropout": float(dropout),
    }
    with open(artifacts_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Training complete. Best validation AUROC: {best_auc:.4f}")
    print(f"Best threshold (max F1): {best_threshold:.2f}")
    print(f"Validation F1: {best_f1:.4f}")
    print(f"Validation Precision: {best_precision:.4f}")
    print(f"Validation Recall: {best_recall:.4f}")


def load_artifacts(artifact_dir: Path):
    checkpoint = torch.load(artifact_dir / "model.pt", map_location="cpu")
    preprocessor = joblib.load(artifact_dir / "preprocessor.joblib")
    with open(artifact_dir / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    model = ReadmissionMLP(
        input_dim=checkpoint["input_dim"],
        hidden_dims=tuple(checkpoint["hidden_dims"]),
        dropout=checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, preprocessor, metadata


def predict(input_path: Path, output_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    artifact_dir = root / "src" / "artifacts"

    model, preprocessor, _ = load_artifacts(artifact_dir)

    df = pd.read_csv(input_path)
    parts = split_dataset(df, has_target=False)
    x = preprocessor.transform(parts.features)
    x_tensor = to_tensor_features(x)

    with torch.no_grad():
        probs = torch.sigmoid(model(x_tensor)).cpu().numpy().reshape(-1)

    result = pd.DataFrame(
        {
            "patient_id": parts.ids,
            "readmission_probability": probs,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train (save artifacts) or run inference (predict) on a CSV file.")
    parser.add_argument("--train", action="store_true", help="Train model and save artifacts.")
    parser.add_argument("--train-csv", type=str, default=None, help="Path to training CSV (default: data/train.csv).")
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=None,
        help="Directory to save model artifacts (default: src/artifacts).",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")

    parser.add_argument("--input", type=str, required=False, help="Path to input CSV for inference.")
    parser.add_argument("--output", type=str, default="predictions.csv", help="Path to output predictions CSV.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.train:
        train_main(
            train_csv=Path(args.train_csv) if args.train_csv else None,
            artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir else None,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
    else:
        if not args.input:
            raise SystemExit("Missing required argument: --input (or use --train).")
        predict(Path(args.input), Path(args.output))
        print(f"Predictions saved to {args.output}")


if __name__ == "__main__":
    main()
