"""
data_simulator.py
=================
MODULE 3 - PRODUCTION BATCH SIMULATOR

Simulates realistic incoming production data batches across 5 scenarios:
  1. Normal Traffic (No Drift)
  2. Moderate Covariate Drift (Inflation / Credit Shift)
  3. Severe Covariate Drift + Performance Drop (Recession Shock)
  4. Severe Input Drift, Stable Performance (Benign Demographic Shift)
  5. Concept Drift (Low Input Drift, Real Label Relationship Changed)
"""

import numpy as np
import pandas as pd

from train_model import TARGET_COL, generate_synthetic_credit_data

SCENARIOS = [
    "1. Normal Production Batch (No Drift)",
    "2. Moderate Drift (Income & Loan Size Shift)",
    "3. Severe Drift + Accuracy Drop (Economic Downturn)",
    "4. Severe Input Drift, Stable Model (Age & Purpose Shift)",
    "5. Concept Drift (Low Input Drift, Label Shift)",
]


def simulate_production_batch(scenario, n_samples=600, include_labels=True, seed=None):
    """
    Generate a simulated production batch matching the chosen scenario.
    If include_labels is False, the target column is dropped to test unlabeled monitoring.
    """
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % 100000)

    rng = np.random.default_rng(seed)
    df = generate_synthetic_credit_data(n_samples=n_samples, random_state=seed)

    if scenario.startswith("1."):
        # Clean distribution matching training baseline
        pass

    elif scenario.startswith("2."):
        # Moderate covariate shift in loan_amount and debt_to_income
        df["loan_amount"] = np.round(df["loan_amount"] * rng.uniform(1.18, 1.32, size=n_samples), 2)
        df["debt_to_income"] = np.round(np.clip(df["debt_to_income"] + rng.normal(0.06, 0.03, size=n_samples), 0.02, 0.85), 3)
        df["loan_purpose"] = rng.choice(
            ["Debt Consolidation", "Home Improvement", "Auto", "Small Business", "Medical"],
            size=n_samples,
            p=[0.55, 0.15, 0.12, 0.10, 0.08],
        )

    elif scenario.startswith("3."):
        # Severe recession shock: credit scores drop, unemployment spikes, DTI rises, default rates surge
        df["credit_score"] = np.clip(df["credit_score"] - rng.integers(65, 115, size=n_samples), 320, 820)
        df["annual_income"] = np.round(df["annual_income"] * rng.uniform(0.68, 0.85, size=n_samples), 2)
        df["debt_to_income"] = np.round(np.clip(df["debt_to_income"] + 0.18, 0.05, 0.92), 3)
        df["employment_type"] = rng.choice(
            ["Salaried", "Self-Employed", "Contract", "Unemployed"],
            size=n_samples,
            p=[0.35, 0.22, 0.23, 0.20],
        )
        # Non-linear shock that degrades the original model's decision boundary
        shock_prob = np.clip(
            0.35 + 0.45 * (df["debt_to_income"] > 0.45).astype(float)
            + 0.30 * (df["employment_type"] == "Unemployed").astype(float)
            - 0.001 * (df["credit_score"] - 550),
            0.05,
            0.95,
        )
        df[TARGET_COL] = (rng.uniform(0, 1, size=n_samples) < shock_prob).astype(int)

    elif scenario.startswith("4."):
        # High input drift on features the Random Forest handles cleanly (age & home_ownership)
        # Demonstrates why high data drift does NOT always mean accuracy dropped!
        df["age"] = rng.integers(45, 78, size=n_samples)
        df["home_ownership"] = rng.choice(
            ["Rent", "Mortgage", "Own"],
            size=n_samples,
            p=[0.10, 0.35, 0.55],
        )
        # Recompute labels using the SAME underlying true relationship
        emp_risk = np.select(
            [df["employment_type"] == "Unemployed", df["employment_type"] == "Contract", df["employment_type"] == "Self-Employed"],
            [1.45, 0.55, 0.30],
            default=-0.25,
        )
        purpose_risk = np.select(
            [df["loan_purpose"] == "Small Business", df["loan_purpose"] == "Medical"],
            [0.50, 0.35],
            default=0.0,
        )
        home_risk = np.where(df["home_ownership"] == "Rent", 0.25, -0.15)
        logit = (
            -2.2
            - 0.014 * (df["credit_score"] - 650)
            + 3.6 * (df["debt_to_income"] - 0.25)
            + 0.000035 * (df["loan_amount"] - 15000)
            - 0.000012 * (df["annual_income"] - 55000)
            - 0.004 * (df["months_employed"] - 48)
            + emp_risk + purpose_risk + home_risk
            + rng.normal(0, 0.45, size=n_samples)
        )
        df[TARGET_COL] = (rng.uniform(0, 1, size=n_samples) < (1 / (1 + np.exp(-logit)))).astype(int)

    elif scenario.startswith("5."):
        # Concept Drift: Input distributions stay identical to baseline,
        # but the hidden relationship between inputs and default flips
        inverted_logit = (
            -0.8
            + 0.012 * (df["credit_score"] - 650)
            - 2.8 * (df["debt_to_income"] - 0.25)
            + np.where(df["loan_purpose"] == "Home Improvement", 1.35, -0.3)
            + rng.normal(0, 0.4, size=n_samples)
        )
        df[TARGET_COL] = (rng.uniform(0, 1, size=n_samples) < (1 / (1 + np.exp(-inverted_logit)))).astype(int)

    if not include_labels and TARGET_COL in df.columns:
        df = df.drop(columns=[TARGET_COL])

    return df