# src/substations/add_substation_distance_to_tiles.py
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point
from shapely import wkb

TILES_IN = Path("data/tiles/tile_table_conus_split.parquet")
SUBS_IN = Path("data/substations/substations.parquet")
OUT = Path("data/tiles/tile_table_conus_split_v2.parquet")

# CONUS-friendly equal-area CRS in meters
CRS_M = "EPSG:5070"


def main():
    if not TILES_IN.exists():
        raise FileNotFoundError(f"Missing tiles file: {TILES_IN}")
    if not SUBS_IN.exists():
        raise FileNotFoundError(f"Missing substations file: {SUBS_IN}")

    # --- Load tiles ---
    tiles_df = pd.read_parquet(TILES_IN)

    # Reconstruct geometry from WKB
    tiles_df["geometry"] = tiles_df["geometry"].apply(wkb.loads)

    tiles = gpd.GeoDataFrame(
        tiles_df,
        geometry="geometry",
        crs="EPSG:5070",  # THIS is the CRS used in your tile grid
    )


    required = {"tile_id", "geometry"}
    missing = required - set(tiles.columns)
    if missing:
        raise ValueError(f"Tiles missing required columns: {missing}. Columns: {list(tiles.columns)}")

    # Ensure tiles have CRS (your tiles are in a projected CRS already in prior steps,
    # but parquet sometimes keeps it; we handle both cases)
    if tiles.crs is None:
        # If you know the CRS used in make_grid.py, set it here.
        # Many CONUS pipelines use EPSG:5070 or EPSG:2163 or EPSG:3857.
        raise ValueError(
            "Tiles GeoDataFrame has no CRS. Set tiles.set_crs(...) to the CRS used in your grid."
        )

    # Use centroid distance
    tiles = tiles.copy()
    tiles["tile_centroid"] = tiles.geometry.centroid
    tiles_cent = tiles.set_geometry("tile_centroid")

    # --- Load substations ---
    subs = gpd.read_parquet(SUBS_IN)
    if subs.crs is None:
        subs = subs.set_crs("EPSG:4326")

    # --- Project both to meters ---
    tiles_m = tiles_cent.to_crs(CRS_M)
    subs_m = subs.to_crs(CRS_M)

    # Optional: reduce substations geometry to speed up nearest search
    # (distance to polygon boundary is okay; representative_point makes it faster but changes semantics)
    # subs_m["geom_for_nn"] = subs_m.geometry
    # subs_m = subs_m.set_geometry("geom_for_nn")

    # --- Nearest neighbor join ---
    # This returns the nearest substation geometry and distance in CRS units (meters).
    nn = gpd.sjoin_nearest(
        tiles_m[["tile_id", "tile_centroid", "state_abb", "split", "y"]],
        subs_m[["geometry"]],
        how="left",
        distance_col="dist_substation_m",
    )

    # Keep one row per tile (sjoin_nearest can return multiple ties; rare, but handle it)
    nn = (
        nn.sort_values(["tile_id", "dist_substation_m"])
          .drop_duplicates("tile_id", keep="first")
          .drop(columns=["index_right"], errors="ignore")
    )

    # Merge back to original tiles table (keep all original columns)
    out = tiles.merge(nn[["tile_id", "dist_substation_m"]], on="tile_id", how="left")

    # Sanity checks
    miss = out["dist_substation_m"].isna().sum()
    if miss:
        # Should be ~0; if nonzero, it typically means CRS mismatch or tiles outside subs coverage
        print(f"[warn] Missing dist_substation_m for {miss} tiles")

    print("[info] dist_substation_m summary (meters):")
    print(out["dist_substation_m"].describe(percentiles=[0.5, 0.9, 0.95, 0.99]))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"[ok] Wrote {OUT}")


if __name__ == "__main__":
    main()
