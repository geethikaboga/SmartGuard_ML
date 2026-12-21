"""
drift_detection.py
==================
MODULE 2 - STATISTICAL DRIFT DETECTION & FEATURE-WISE EXPLANATION

Implements:
  - Kolmogorov-Smirnov (KS) two-sample test (numerical features)
  - Population Stability Index (PSI) (numerical & categorical features)
  - Chi-Square contingency test (categorical features)
  - Feature-level & dataset-level drift severity classification
  - Automated plain-English explanations for each drifted feature
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp


def calculate_psi_numerical(expected, actual, bins=10):
    """Compute Population Stability Index (PSI) for a continuous numerical feature."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.unique(np.percentile(expected, quantiles))
    if len(bin_edges) < 3:
        bin_edges = np.linspace(min(expected.min(), actual.min()), max(expected.max(), actual.max()), bins + 1)

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=bin_edges)
    act_counts, _ = np.histogram(actual, bins=bin_edges)

    eps = 1e-6
    exp_pct = np.maximum(exp_counts / len(expected), eps)
    act_pct = np.maximum(act_counts / len(actual), eps)

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(max(psi, 0.0))


def calculate_psi_categorical(expected_series, actual_series):
    """Compute Population Stability Index (PSI) for a categorical feature."""
    exp_counts = expected_series.fillna("MISSING").value_counts(normalize=True)
    act_counts = actual_series.fillna("MISSING").value_counts(normalize=True)

    categories = sorted(set(exp_counts.index).union(set(act_counts.index)))
    eps = 1e-6

    psi = 0.0
    for cat in categories:
        e = max(float(exp_counts.get(cat, 0.0)), eps)
        a = max(float(act_counts.get(cat, 0.0)), eps)
        psi += (a - e) * np.log(a / e)

    return float(max(psi, 0.0))


def classify_feature_severity(psi, p_value, alpha=0.05):
    """
    Classify individual feature drift severity using standard PSI thresholds
    combined with statistical significance (p-value < alpha).
      - PSI >= 0.25                    -> High
      - 0.10 <= PSI < 0.25 or p < 0.01 -> Medium
      - PSI < 0.10 and p >= alpha      -> Low
    """
    if psi >= 0.25:
        return "High", True
    if psi >= 0.10 or (p_value is not None and p_value < 0.01):
        return "Medium", True
    if p_value is not None and p_value < alpha:
        return "Medium", True
    return "Low", False


def _explain_numerical_drift(feature, ref_s, cur_s, psi, p_val, severity):
    """Generate a specific, plain-English explanation of numerical shift."""
    ref_mean, cur_mean = float(ref_s.mean()), float(cur_s.mean())
    ref_std, cur_std = float(ref_s.std()), float(cur_s.std())

    pct_change = ((cur_mean - ref_mean) / (abs(ref_mean) + 1e-9)) * 100
    direction = "increased" if cur_mean > ref_mean else "decreased"

    if severity == "Low":
        return (
            f"Stable distribution (PSI={psi:.3f}, KS p={p_val:.3f}). "
            f"Mean shifted slightly from {ref_mean:,.2f} to {cur_mean:,.2f} ({pct_change:+.1f}%)."
        )

    spread_note = ""
    if ref_std > 0 and abs(cur_std - ref_std) / ref_std > 0.20:
        spread_dir = "widened" if cur_std > ref_std else "narrowed"
        spread_note = f" Spread {spread_dir} (std {ref_std:,.2f} -> {cur_std:,.2f})."

    return (
        f"{severity} drift detected (PSI={psi:.3f}, KS p={p_val:.4f}). "
        f"Mean {direction} from {ref_mean:,.2f} to {cur_mean:,.2f} ({pct_change:+.1f}%).{spread_note}"
    )


def _explain_categorical_drift(feature, ref_s, cur_s, psi, p_val, severity):
    """Generate a specific, plain-English explanation of category share shift."""
    ref_dist = ref_s.fillna("MISSING").value_counts(normalize=True)
    cur_dist = cur_s.fillna("MISSING").value_counts(normalize=True)
    all_cats = sorted(set(ref_dist.index).union(set(cur_dist.index)))

    diffs = {cat: float(cur_dist.get(cat, 0.0) - ref_dist.get(cat, 0.0)) for cat in all_cats}
    top_cat = max(diffs, key=lambda c: abs(diffs[c]))
    delta_pp = diffs[top_cat] * 100

    if severity == "Low":
        return (
            f"Category proportions remain stable (PSI={psi:.3f}, Chi2 p={p_val:.3f}). "
            f"Largest shift is '{top_cat}' ({delta_pp:+.1f} pp)."
        )

    direction = "rose" if delta_pp > 0 else "dropped"
    return (
        f"{severity} categorical drift (PSI={psi:.3f}, Chi2 p={p_val:.4f}). "
        f"Share of '{top_cat}' {direction} from {ref_dist.get(top_cat, 0)*100:.1f}% "
        f"to {cur_dist.get(top_cat, 0)*100:.1f}% ({delta_pp:+.1f} pp)."
    )


def detect_drift(reference_df, current_df, numerical_features, categorical_features, alpha=0.05):
    """
    Run full drift analysis between reference_df and current_df.

    Returns:
      drift_summary (dict) -> keys expected by recommendations.py & database.py:
          n_rows, n_checked, n_drifted, drift_share, avg_psi, max_psi,
          overall_severity, drifted_features
      feature_results (pd.DataFrame) -> per-feature stats, severity, and explanation
    """
    records = []

    for col in numerical_features:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_s = reference_df[col].dropna()
        cur_s = current_df[col].dropna()

        ks_stat, p_val = ks_2samp(ref_s, cur_s)
        psi = calculate_psi_numerical(ref_s, cur_s)
        severity, is_drifted = classify_feature_severity(psi, p_val, alpha=alpha)
        explanation = _explain_numerical_drift(col, ref_s, cur_s, psi, p_val, severity)

        records.append({
            "feature": col,
            "type": "Numerical",
            "test_used": "KS Test + PSI",
            "statistic": round(float(ks_stat), 4),
            "p_value": round(float(p_val), 4),
            "psi": round(float(psi), 4),
            "severity": severity,
            "drifted": bool(is_drifted),
            "ref_mean_or_top": f"{ref_s.mean():,.2f}",
            "cur_mean_or_top": f"{cur_s.mean():,.2f}",
            "explanation": explanation,
        })

    for col in categorical_features:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_s = reference_df[col].fillna("MISSING").astype(str)
        cur_s = current_df[col].fillna("MISSING").astype(str)

        # Build aligned contingency table for Chi-Square test
        all_cats = sorted(set(ref_s.unique()).union(set(cur_s.unique())))
        ref_counts = [int((ref_s == c).sum()) for c in all_cats]
        cur_counts = [int((cur_s == c).sum()) for c in all_cats]
        contingency = np.array([ref_counts, cur_counts])

        if contingency.shape[1] > 1:
            chi2_stat, p_val, _, _ = chi2_contingency(contingency)
        else:
            chi2_stat, p_val = 0.0, 1.0

        psi = calculate_psi_categorical(ref_s, cur_s)
        severity, is_drifted = classify_feature_severity(psi, p_val, alpha=alpha)
        explanation = _explain_categorical_drift(col, ref_s, cur_s, psi, p_val, severity)

        ref_top = f"{ref_s.mode()[0]} ({ref_s.value_counts(normalize=True).iloc[0]*100:.0f}%)"
        cur_top = f"{cur_s.mode()[0]} ({cur_s.value_counts(normalize=True).iloc[0]*100:.0f}%)"

        records.append({
            "feature": col,
            "type": "Categorical",
            "test_used": "Chi-Square + PSI",
            "statistic": round(float(chi2_stat), 4),
            "p_value": round(float(p_val), 4),
            "psi": round(float(psi), 4),
            "severity": severity,
            "drifted": bool(is_drifted),
            "ref_mean_or_top": ref_top,
            "cur_mean_or_top": cur_top,
            "explanation": explanation,
        })

    feature_df = pd.DataFrame(records)
    # Sort by PSI descending so highest drift features appear first
    if not feature_df.empty:
        feature_df = feature_df.sort_values(by="psi", ascending=False).reset_index(drop=True)

    n_checked = len(feature_df)
    drifted_df = feature_df[feature_df["drifted"]] if n_checked > 0 else pd.DataFrame()
    n_drifted = len(drifted_df)
    drifted_features = drifted_df["feature"].tolist() if n_drifted > 0 else []

    drift_share = float(n_drifted / n_checked) if n_checked > 0 else 0.0
    avg_psi = float(feature_df["psi"].mean()) if n_checked > 0 else 0.0
    max_psi = float(feature_df["psi"].max()) if n_checked > 0 else 0.0
    high_count = int((feature_df["severity"] == "High").sum()) if n_checked > 0 else 0

    # Overall dataset-level severity classification
    if max_psi >= 0.25 or high_count >= 2 or drift_share >= 0.45:
        overall_severity = "High"
    elif max_psi >= 0.10 or n_drifted >= 2 or drift_share >= 0.20:
        overall_severity = "Medium"
    else:
        overall_severity = "Low"

    drift_summary = {
        "n_rows": int(len(current_df)),
        "n_checked": int(n_checked),
        "n_drifted": int(n_drifted),
        "drift_share": round(drift_share, 4),
        "avg_psi": round(avg_psi, 4),
        "max_psi": round(max_psi, 4),
        "overall_severity": overall_severity,
        "drifted_features": drifted_features,
    }

    return drift_summary, feature_df