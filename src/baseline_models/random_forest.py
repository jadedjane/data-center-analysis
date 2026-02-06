"""
Random Forest baseline for county-level data center presence prediction.

Protocol:
- Same dataset, target, split, and primary metric as logistic regression
- Uses a fixed, defensible baseline configuration (not tuned)
- Reports PR-AUC and feature importances

Data:
- data/features_county_universe_v2.csv
Target:
- dc_present (0/1)

Notes:
- Random Forest does not require feature scaling.
- We keep the feature set consistent with the (spatial) baseline comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score


DATA_PATH = "data/features_county_universe_v2.csv"
TARGET_COL = "dc_present"
ID_COLS = ["county_geoid", "state_abb", "county_name"]

RANDOM_STATE = 42
TEST_SIZE = 0.2


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average Precision (PR-AUC)."""
    return float(average_precision_score(y_true, y_score))


def make_rf() -> RandomForestClassifier:
    """
    Defensible baseline configuration (minimal, not tuned).
    - min_samples_leaf=10 controls overfitting on rare positives.
    - class_weight='balanced' addresses ~6.6% positive rate.
    """
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def main() -> None:
    df = pd.read_csv(DATA_PATH, dtype={"county_geoid": str})

    # Basic sanity: ensure expected columns exist
    required = set(ID_COLS + [TARGET_COL])
    missing_req = required - set(df.columns)
    if missing_req:
        raise ValueError(f"Missing required columns: {sorted(missing_req)}")

    # Feature set (aligned with baseline protocol)
    feature_cols = [
        # NOTE: Keep this consistent with your comparison decisions.
        # If you previously removed leakage-prone counts for logistic,
        # you may also remove them here. See comment below.
        "elec_price_cents_kwh",
        "n_neighbors",
        "neighbor_dc_share",
        "mean_neighbor_elec_price",
        "total_shared_boundary_m",
    ]

    missing_feats = [c for c in feature_cols if c not in df.columns]
    if missing_feats:
        raise ValueError(f"Missing feature columns: {missing_feats}")

    X = df[feature_cols].copy()
    y = df[TARGET_COL].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    rf = make_rf()
    rf.fit(X_train, y_train)

    proba = rf.predict_proba(X_test)[:, 1]
    score = pr_auc(y_test, proba)

    print(f"Data: {DATA_PATH}")
    print(f"Rows: {len(df)} | Positive rate: {df[TARGET_COL].mean():.4f}")
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    print()
    print(f"Random Forest PR-AUC: {score:.4f}")
    print()

    # Feature importances
    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("Feature importances:")
    print(importances)

    # Optional: top-k preview of highest-risk predictions for inspection
    # (useful sanity check; not needed for baseline report)
    top = (
        df.loc[X_test.index, ID_COLS]
        .assign(y_true=y_test, y_score=proba)
        .sort_values("y_score", ascending=False)
        .head(10)
    )
    print("\nTop-10 predicted counties (for sanity check):")
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
