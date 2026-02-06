"""
Baseline logistic regression models for county-level data center presence.

IMPORTANT:
We exclude label-derived count features (n_datacenters / n_buildings / n_campuses)
because they deterministically encode the target (dc_present) and would cause leakage.

We compare:
- Model A: Non-spatial baseline (electricity price only)
- Model B: Spatial baseline (electricity + adjacency-derived features)

Metric:
- PR-AUC (Average Precision), appropriate for class imbalance (~6.6% positives)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score


DATA_PATH = "data/features_county_universe_v2.csv"
TARGET_COL = "dc_present"
ID_COLS = ["county_geoid", "state_abb", "county_name"]

RANDOM_STATE = 42
TEST_SIZE = 0.2


def make_logistic_pipeline() -> Pipeline:
    """Standardized logistic regression with class balancing."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    solver="liblinear",
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average Precision (PR-AUC)."""
    return float(average_precision_score(y_true, y_score))


def fit_and_eval(df: pd.DataFrame, feature_cols: list[str], name: str) -> dict:
    """Train/evaluate a model for a given feature set."""
    X = df[feature_cols].copy()
    y = df[TARGET_COL].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    model = make_logistic_pipeline()
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    score = pr_auc(y_test, proba)

    # Coefficients are on standardized features because of StandardScaler
    coefs = pd.Series(
        model.named_steps["clf"].coef_[0],
        index=feature_cols,
    ).sort_values(key=np.abs, ascending=False)

    odds = np.exp(coefs)

    return {
        "name": name,
        "feature_cols": feature_cols,
        "pr_auc": score,
        "coefs": coefs,
        "odds_ratios": odds,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "pos_rate": float(df[TARGET_COL].mean()),
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH, dtype={"county_geoid": str})

    # Basic sanity: ensure expected columns exist
    required = set(ID_COLS + [TARGET_COL])
    missing_req = required - set(df.columns)
    if missing_req:
        raise ValueError(f"Missing required columns: {sorted(missing_req)}")

    # ---- Clean, non-leaky feature sets ----
    # Model A: non-spatial baseline
    features_A = [
        "elec_price_cents_kwh",
    ]

    # Model B: spatial baseline (adjacency-derived)
    features_B = features_A + [
        "n_neighbors",
        "neighbor_dc_share",
        "mean_neighbor_elec_price",
        "total_shared_boundary_m",
    ]

    # Verify all features exist
    for feat_set, name in [(features_A, "A"), (features_B, "B")]:
        missing = [c for c in feat_set if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns for Model {name}: {missing}")

    # Fit + evaluate
    res_A = fit_and_eval(df, features_A, name="Model A (non-spatial)")
    res_B = fit_and_eval(df, features_B, name="Model B (spatial)")

    # Report
    print(f"Data: {DATA_PATH}")
    print(f"Rows: {len(df)} | Positive rate: {res_A['pos_rate']:.4f}")
    print(f"Train size: {res_A['n_train']} | Test size: {res_A['n_test']}")
    print()

    print(f"{res_A['name']} PR-AUC: {res_A['pr_auc']:.4f}")
    print(f"{res_B['name']} PR-AUC: {res_B['pr_auc']:.4f}")
    print(f"PR-AUC lift (B - A): {res_B['pr_auc'] - res_A['pr_auc']:.4f}")
    print()

    print("Model B coefficients (standardized):")
    print(res_B["coefs"])
    print()

    print("Model B odds ratios (per +1 SD increase):")
    print(res_B["odds_ratios"])


if __name__ == "__main__":
    main()

