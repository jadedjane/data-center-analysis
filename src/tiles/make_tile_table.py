# src/tiles/make_tile_table.py
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

TILES_PATH = Path("data/tiles/tile_index_conus.parquet")
LABELS_PATH = Path("data/tiles/tile_labels_conus.parquet")
COUNTIES_SHP = Path("data/tiger_counties_2025/tl_2025_us_county.shp")

OUT_PATH = Path("data/tiles/tile_table_conus.parquet")

MAX_STATEFP = 56  # keep 50 states + DC (drop territories)

# STATEFP (2-digit string) -> USPS state abbreviation
STATEFP_TO_ABB = {
    "01": "AL","02": "AK","04": "AZ","05": "AR","06": "CA","08": "CO","09": "CT","10": "DE","11": "DC","12": "FL",
    "13": "GA","15": "HI","16": "ID","17": "IL","18": "IN","19": "IA","20": "KS","21": "KY","22": "LA","23": "ME",
    "24": "MD","25": "MA","26": "MI","27": "MN","28": "MS","29": "MO","30": "MT","31": "NE","32": "NV","33": "NH",
    "34": "NJ","35": "NM","36": "NY","37": "NC","38": "ND","39": "OH","40": "OK","41": "OR","42": "PA","44": "RI",
    "45": "SC","46": "SD","47": "TN","48": "TX","49": "UT","50": "VT","51": "VA","53": "WA","54": "WV","55": "WI",
    "56": "WY",
}

def main():
    if not TILES_PATH.exists():
        raise FileNotFoundError(f"Missing {TILES_PATH}")
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Missing {LABELS_PATH}")
    if not COUNTIES_SHP.exists():
        raise FileNotFoundError(f"Missing {COUNTIES_SHP}")

    tiles = gpd.read_parquet(TILES_PATH)
    labels = pd.read_parquet(LABELS_PATH)

    counties = gpd.read_file(COUNTIES_SHP).to_crs(tiles.crs)

    # Verify expected columns exist
    required = {"STATEFP", "geometry"}
    missing = required - set(counties.columns)
    if missing:
        raise ValueError(f"County shapefile missing columns: {missing}. Columns: {list(counties.columns)}")

    # Filter to states + DC; remove territories
    counties["STATEFP"] = counties["STATEFP"].astype(str).str.zfill(2)
    counties = counties[counties["STATEFP"].astype(int) <= MAX_STATEFP].copy()

    # Create state_abb from STATEFP lookup
    counties["state_abb"] = counties["STATEFP"].map(STATEFP_TO_ABB)

    # Representative points for stable state assignment
    tile_pts = tiles[["tile_id", "geometry"]].copy()
    tile_pts["geometry"] = tile_pts.geometry.representative_point()

    joined = gpd.sjoin(
        tile_pts,
        counties[["state_abb", "geometry"]],
        how="left",
        predicate="within",
    )

    tile_state = joined[["tile_id", "state_abb"]].copy()

    # Merge tile index + labels + state
    out = tiles.merge(labels, on="tile_id", how="left").merge(tile_state, on="tile_id", how="left")
    out["y"] = out["y"].fillna(0).astype(int)
    out["n_dc"] = out["n_dc"].fillna(0).astype(int)

    # Drop any tiles that don't map cleanly to a state (rare coastal artifacts)
    before = len(out)
    out = out.dropna(subset=["state_abb"]).copy()
    after = len(out)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)

    print(f"[ok] Wrote {OUT_PATH}")
    print("Rows:", after, "| dropped (no state):", before - after)
    print("Positives:", int(out["y"].sum()))
    print("Positive rate:", float(out["y"].mean()))
    print(out[["tile_id", "state_abb", "y", "n_dc"]].head())

    # Helpful: positives per state (for picking held-out test states)
    per_state = out.groupby("state_abb")["y"].sum().sort_values(ascending=False)
    print("\nPositives per state (top 15):")
    print(per_state.head(15))


if __name__ == "__main__":
    main()
