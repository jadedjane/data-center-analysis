# src/tiles/clip_grid_to_us.py
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

TILES_IN = Path("data/tiles/tile_index.parquet")
LABELS_IN = Path("data/tiles/tile_labels.parquet")

COUNTIES_SHP = Path("data/tiger_counties_2025/tl_2025_us_county.shp")

TILES_OUT = Path("data/tiles/tile_index_conus.parquet")
LABELS_OUT = Path("data/tiles/tile_labels_conus.parquet")

# Keep only the 50 states + DC; exclude territories.
# TIGER STATEFP: 01-56 include states + DC; territories > 56.
MAX_STATEFP = 56

def main():
    if not TILES_IN.exists():
        raise FileNotFoundError(f"Missing {TILES_IN}")
    if not LABELS_IN.exists():
        raise FileNotFoundError(f"Missing {LABELS_IN}")
    if not COUNTIES_SHP.exists():
        raise FileNotFoundError(f"Missing {COUNTIES_SHP}")

    tiles = gpd.read_parquet(TILES_IN)

    # Load counties and project to same CRS as tiles (EPSG:5070)
    counties = gpd.read_file(COUNTIES_SHP).to_crs(tiles.crs)

    # Filter to states + DC (drop territories). Optionally drop AK/HI later.
    counties["STATEFP"] = counties["STATEFP"].astype(int)
    counties = counties[counties["STATEFP"] <= MAX_STATEFP].copy()

    # Spatial join: keep tiles that intersect at least one county polygon
    tiles = tiles[["tile_id", "geometry", "row", "col", "x0", "y0", "x1", "y1"]].copy()
    joined = gpd.sjoin(tiles, counties[["geometry"]], how="inner", predicate="intersects")
    keep_ids = joined["tile_id"].drop_duplicates()

    tiles_conus = tiles[tiles["tile_id"].isin(keep_ids)].copy()
    tiles_conus.to_parquet(TILES_OUT, index=False)

    labels = pd.read_parquet(LABELS_IN)
    labels_conus = labels[labels["tile_id"].isin(set(keep_ids))].copy()
    labels_conus.to_parquet(LABELS_OUT, index=False)

    pos = int(labels_conus["y"].sum())
    n = len(labels_conus)
    print(f"[ok] Wrote {TILES_OUT}")
    print(f"[ok] Wrote {LABELS_OUT}")
    print("Tiles (CONUS):", n)
    print("Positives (CONUS):", pos)
    print("Positive rate:", pos / n if n else 0)

if __name__ == "__main__":
    main()
