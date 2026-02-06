# src/tiles/build_grids.py
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd

IN_PATH = Path("data/tiles/tile_table_conus_split_v4.parquet")
OUT_DIR = Path("data/tiles/grids")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "log_dist_substation_m",
    "log_dist_tx_m",
    "log_dist_road_m",
    "log_tx_len_m_in_tile",
    "log_road_len_m_in_tile",
]


def main():
    if not IN_PATH.exists():
        raise FileNotFoundError(f"Missing {IN_PATH}")

    df = pd.read_parquet(IN_PATH).copy()

    # --- derive log features safely ---
    for col in ["dist_substation_m", "dist_tx_m", "dist_road_m"]:
        if col not in df.columns:
            raise ValueError(f"Missing {col}. Columns: {list(df.columns)}")
        df[col] = df[col].astype(float)

    if "tx_len_m_in_tile" not in df.columns or "road_len_m_in_tile" not in df.columns:
        raise ValueError(
            "Missing tx_len_m_in_tile / road_len_m_in_tile. "
            f"Columns: {list(df.columns)}"
        )

    df["log_dist_substation_m"] = np.log1p(df["dist_substation_m"]).astype(np.float32)
    df["log_dist_tx_m"] = np.log1p(df["dist_tx_m"]).astype(np.float32)
    df["log_dist_road_m"] = np.log1p(df["dist_road_m"]).astype(np.float32)
    df["log_tx_len_m_in_tile"] = np.log1p(df["tx_len_m_in_tile"].astype(float)).astype(np.float32)
    df["log_road_len_m_in_tile"] = np.log1p(df["road_len_m_in_tile"].astype(float)).astype(np.float32)

    required = {"row", "col", "y", "split"} | set(FEATURE_COLS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}. Columns: {list(df.columns)}")

    # Re-index row/col to start at 0
    df["row0"] = df["row"] - df["row"].min()
    df["col0"] = df["col"] - df["col"].min()

    H = int(df["row0"].max() + 1)
    W = int(df["col0"].max() + 1)
    C = len(FEATURE_COLS)

    print(f"[info] Grid shape will be: C={C}, H={H}, W={W}")
    print(f"[info] Tiles: {len(df)} | expected H*W={H*W}")

    X = np.full((C, H, W), np.nan, dtype=np.float32)
    Y = np.full((H, W), -1, dtype=np.int8)
    SPLIT = np.full((H, W), -1, dtype=np.int8)  # -1 missing, 0 train, 1 test

    r = df["row0"].to_numpy()
    c = df["col0"].to_numpy()

    for i, col in enumerate(FEATURE_COLS):
        X[i, r, c] = df[col].to_numpy(dtype=np.float32)

    Y[r, c] = df["y"].astype(np.int8).to_numpy()

    split_map = {"train": 0, "test": 1}
    SPLIT[r, c] = df["split"].map(split_map).astype(np.int8).to_numpy()

    missing_cells = int(np.sum(Y == -1))
    present_cells = int(np.sum(Y != -1))
    print(f"[info] Present cells: {present_cells} | Missing (outside CONUS): {missing_cells}")

    np.save(OUT_DIR / "X.npy", X)
    np.save(OUT_DIR / "Y.npy", Y)
    np.save(OUT_DIR / "SPLIT.npy", SPLIT)

    meta = {
        "feature_cols": FEATURE_COLS,
        "H": H,
        "W": W,
        "C": C,
        "row_min_original": int(df["row"].min()),
        "col_min_original": int(df["col"].min()),
        "tiles_present": present_cells,
        "tiles_total_rows": int(len(df)),
        "positive_count_present": int((df["y"] == 1).sum()),
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[ok] Wrote {OUT_DIR}/X.npy, Y.npy, SPLIT.npy, meta.json")

    print("[sanity] X nan ratio:", float(np.isnan(X).mean()))
    print("[sanity] Y positives:", int((Y == 1).sum()), "| Y present:", int((Y != -1).sum()))


if __name__ == "__main__":
    main()
