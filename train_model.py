"""
train_model.py
==============
MODULE 1 - DATA GENERATION, BASELINE STORAGE & MODEL TRAINING

Trains a Random Forest Classifier on a realistic credit-risk dataset
with both numerical and categorical features, saves the trained model
and baseline reference data, and computes baseline evaluation metrics.
"""

import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

BASELINE_DATA_PATH = os.path.join(DATA_DIR, "baseline_reference.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "rf_model.joblib")
METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")

NUMERICAL_FEATURES = [
    "age",
    "annual_income",
    "credit_score",
    "loan_amount",
    "debt_to_income",
    "months_employed",
]

CATEGORICAL_FEATURES = [
    "employment_type",
    "home_ownership",
    "loan_purpose",
]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "default"


def ensure_dirs():
    """Ensure data/ and models/ directories exist."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)


def generate_synthetic_credit_data(n_samples=3000, random_state=42):
    """Create a realistic synthetic credit dataset with true underlying signal."""
    rng = np.random.default_rng(random_state)

    age = rng.integers(21, 70, size=n_samples)
    annual_income = np.round(rng.lognormal(mean=10.9, sigma=0.45, size=n_samples), 2)
    annual_income = np.clip(annual_income, 18000, 250000)

    credit_score = np.clip(rng.normal(loc=685, scale=65, size=n_samples), 350, 850).astype(int)
    loan_amount = np.round(rng.uniform(3000, 45000, size=n_samples), 2)
    debt_to_income = np.round(np.clip(rng.beta(a=2.2, b=5.0, size=n_samples) * 0.75, 0.02, 0.75), 3)
    months_employed = rng.integers(0, 240, size=n_samples)

    employment_type = rng.choice(
        ["Salaried", "Self-Employed", "Contract", "Unemployed"],
        size=n_samples,
        p=[0.62, 0.20, 0.13, 0.05],
    )
    home_ownership = rng.choice(
        ["Rent", "Mortgage", "Own"],
        size=n_samples,
        p=[0.45, 0.40, 0.15],
    )
    loan_purpose = rng.choice(
        ["Debt Consolidation", "Home Improvement", "Auto", "Small Business", "Medical"],
        size=n_samples,
        p=[0.42, 0.22, 0.18, 0.10, 0.08],
    )

    # Underlying risk logit combining numerical and categorical drivers
    emp_risk = np.select(
        [employment_type == "Unemployed", employment_type == "Contract", employment_type == "Self-Employed"],
        [1.45, 0.55, 0.30],
        default=-0.25,
    )
    purpose_risk = np.select(
        [loan_purpose == "Small Business", loan_purpose == "Medical"],
        [0.50, 0.35],
        default=0.0,
    )
    home_risk = np.where(home_ownership == "Rent", 0.25, -0.15)

    logit = (
        -2.2
        - 0.014 * (credit_score - 650)
        + 3.6 * (debt_to_income - 0.25)
        + 0.000035 * (loan_amount - 15000)
        - 0.000012 * (annual_income - 55000)
        - 0.004 * (months_employed - 48)
        + emp_risk
        + purpose_risk
        + home_risk
        + rng.normal(0, 0.45, size=n_samples)
    )

    prob_default = 1 / (1 + np.exp(-logit))
    default = (rng.uniform(0, 1, size=n_samples) < prob_default).astype(int)

    df = pd.DataFrame({
        "age": age,
        "annual_income": annual_income,
        "credit_score": credit_score,
        "loan_amount": loan_amount,
        "debt_to_income": debt_to_income,
        "months_employed": months_employed,
        "employment_type": employment_type,
        "home_ownership": home_ownership,
        "loan_purpose": loan_purpose,
        TARGET_COL: default,
    })
    return df


def build_pipeline(random_state=42):
    """Build preprocessing + Random Forest pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


def compute_classification_metrics(y_true, y_pred, y_prob=None):
    """Compute standard binary classification metrics."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_prob is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = None
    return metrics


def train_and_save_model(df=None, version=None, random_state=42):
    """
    Train Random Forest on baseline or updated data, save artifacts,
    and return metadata dictionary.
    """
    ensure_dirs()

    if df is None:
        df = generate_synthetic_credit_data(n_samples=3000, random_state=random_state)

    X = df[ALL_FEATURES]
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )

    pipeline = build_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    baseline_metrics = compute_classification_metrics(y_test, y_pred, y_prob)

    if version is None:
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                prev = json.load(f)
            prev_num = int(prev.get("version", "v1.0").replace("v", "").split(".")[0])
            version = f"v{prev_num + 1}.0"
        else:
            version = "v1.0"

    # Save reference dataset (training split used as drift baseline)
    baseline_ref = X_train.copy()
    baseline_ref[TARGET_COL] = y_train.values
    baseline_ref.to_csv(BASELINE_DATA_PATH, index=False)

    # Save model
    joblib.dump(pipeline, MODEL_PATH)

    metadata = {
        "version": version,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_train_rows": int(len(X_train)),
        "n_test_rows": int(len(X_test)),
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_features": ALL_FEATURES,
        "target_col": TARGET_COL,
        "baseline_metrics": baseline_metrics,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def load_artifacts():
    """Load model, baseline dataframe, and metadata (auto-trains if missing)."""
    ensure_dirs()
    if not (os.path.exists(MODEL_PATH) and os.path.exists(BASELINE_DATA_PATH) and os.path.exists(METADATA_PATH)):
        train_and_save_model(version="v1.0")

    model = joblib.load(MODEL_PATH)
    baseline_df = pd.read_csv(BASELINE_DATA_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return model, baseline_df, metadata


if __name__ == "__main__":
    meta = train_and_save_model(version="v1.0")
    print(f"Model {meta['version']} trained and saved successfully.")
    print("Baseline Test Metrics:", json.dumps(meta["baseline_metrics"], indent=2))