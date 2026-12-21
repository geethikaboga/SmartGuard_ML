"""
performance.py
==============
MODULE 4 - MODEL PERFORMANCE EVALUATION & BASELINE COMPARISON

Evaluates the Random Forest model on incoming production batches when
ground-truth labels are present, compares metrics against baseline test
performance, and calculates max_drop for recommendations.py.
"""

import pandas as pd
from sklearn.metrics import confusion_matrix

from train_model import ALL_FEATURES, TARGET_COL, compute_classification_metrics


def evaluate_model_performance(model, batch_df, baseline_metrics, target_col=TARGET_COL):
    """
    Evaluate model predictions on batch_df and compare with baseline_metrics.

    Returns a dict compatible with recommendations.py and database.py:
      labels_available -> bool
      predictions      -> np.ndarray of predicted classes
      probabilities    -> np.ndarray of positive-class probabilities
      metrics          -> dict (accuracy, precision, recall, f1, roc_auc) or None
      baseline_metrics -> dict from model metadata
      drops            -> dict of (baseline - current) per metric
      max_drop         -> float (largest drop among accuracy and f1) or None
      confusion_matrix -> 2x2 list [[TN, FP], [FN, TP]] or None
      comparison_df    -> DataFrame comparing Baseline vs Current Batch
    """
    X = batch_df[ALL_FEATURES]
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    has_labels = (
        target_col in batch_df.columns
        and batch_df[target_col].dropna().shape[0] == len(batch_df)
        and len(batch_df) > 0
    )

    if not has_labels:
        return {
            "labels_available": False,
            "predictions": y_pred,
            "probabilities": y_prob,
            "metrics": None,
            "baseline_metrics": baseline_metrics,
            "drops": {},
            "max_drop": None,
            "confusion_matrix": None,
            "comparison_df": None,
        }

    y_true = batch_df[target_col].astype(int).values
    current_metrics = compute_classification_metrics(y_true, y_pred, y_prob)

    tracked_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    drops = {}
    rows = []

    for k in tracked_keys:
        base_val = baseline_metrics.get(k)
        curr_val = current_metrics.get(k)
        if base_val is not None and curr_val is not None:
            drop = float(base_val - curr_val)
            drops[k] = drop
            rows.append({
                "Metric": k.upper().replace("_", "-"),
                "Baseline": round(base_val, 4),
                "Current Batch": round(curr_val, 4),
                "Change": round(-drop, 4),
            })

    # Core drop used by recommendations.py (largest drop across accuracy and f1)
    core_drops = [drops[k] for k in ("accuracy", "f1") if k in drops]
    max_drop = float(max(core_drops)) if core_drops else 0.0

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    comparison_df = pd.DataFrame(rows)

    return {
        "labels_available": True,
        "predictions": y_pred,
        "probabilities": y_prob,
        "metrics": current_metrics,
        "baseline_metrics": baseline_metrics,
        "drops": drops,
        "max_drop": max_drop,
        "confusion_matrix": cm,
        "comparison_df": comparison_df,
    }