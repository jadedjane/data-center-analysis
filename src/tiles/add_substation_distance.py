from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

# Geo stack
import geopandas as gpd
from shapely.geometry import Point

DATA_IN = Path("data/tiles/tile_table_conus_split.parquet")

# Put ONE of these in data/substations/
SUBSTATION_CANDIDATES = [
    Path("data/substations/substations.gpkg"),
    Path("data/substations/substations.shp"),
    Path("data/substations/substations.geojson"),
    Path("data/substations/substations.csv"),
]

DATA_OUT = Path("data/tiles/tile_table_conus_split_subdist.parquet")

# Your tiles are in a projected grid (meters). We will use EPSG:5070 consistently.
TARGET_CRS = "EPSG:5070"


def load_substations() -> gpd.GeoDataFrame:
    src = next((p for p in SUBSTATION_CANDIDATES if p.exists()), None)
    if src is None:
        raise FileNotFoundError(
            "No substation file found. Add one of:\n"
            + "\n".join([f"  - {p}" for p in SUBSTATION_CANDIDATES])
        )

    print(f"[info] Using substations file: {src}")

    if src.suffix.lower() == ".csv":
        df = pd.read_csv(src)
        # Require lon/lat columns
        lon_col = next((c for c in df.columns if c.lower() in {"lon", "longitude"}), None)
        lat_col = next((c for c in df.columns if c.lower() in {"lat", "latitude"}), None)
        if lon_col is None or lat_col is None:
            raise ValueError("CSV must contain lon/lat columns (e.g., 'lon','lat').")

        gdf = gpd.GeoDataFrame(
            df,
            geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
            crs="EPSG:4326",
        )
    else:
        gdf = gpd.read_file(src)

        # If it’s not already point geometry, convert to representative points
        if not all(gdf.geometry.geom_type.isin(["Point"])):
            gdf["geometry"] = gdf.geometry.representative_point()

        # If CRS missing, you must fix it (we cannot guess safely)
        if gdf.crs is None:
            raise ValueError(
                f"Substation file {src} has no CRS. Set it explicitly before using."
            )

    # Project to match tile grid CRS (meters)
    gdf = gdf.to_crs(TARGET_CRS)

    # Keep only valid geometries
    gdf = gdf[~gdf.geometry.isna()].copy()
    gdf = gdf[gdf.is_valid].copy()

    if len(gdf) == 0:
        raise ValueError("No valid substation geometries after loading.")

    return gdf


def build_tile_points(df: pd.DataFrame) -> gpd.GeoDataFrame:
    required = {"tile_id", "x0", "y0", "x1", "y1"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required tile columns: {missing}")

    # centroid in projected meters
    x = (df["x0"].astype(float) + df["x1"].astype(float)) / 2.0
    y = (df["y0"].astype(float) + df["y1"].astype(float)) / 2.0

    gdf = gpd.GeoDataFrame(
        df[["tile_id"]].copy(),
        geometry=[Point(xx, yy) for xx, yy in zip(x, y)],
        crs=TARGET_CRS,
    )
    return gdf


def nearest_distance_m(tiles: gpd.GeoDataFrame, subs: gpd.GeoDataFrame) -> np.ndarray:
    """
    Prefer geopandas sjoin_nearest (fast, clean). Fall back to KDTree if needed.
    Returns array of distances in meters, aligned to tiles order.
    """
    # geopandas sjoin_nearest is simplest if available
    try:
        joined = gpd.sjoin_nearest(
            tiles,
            subs[["geometry"]].copy(),
            how="left",
            distance_col="dist_m",
        )
        # preserve original order
        joined = joined.sort_index()
        return joined["dist_m"].to_numpy(dtype=float)
    except Exception as e:
        print(f"[warn] sjoin_nearest failed ({type(e).__name__}: {e}). Falling back to KDTree.")

    # KDTree fallback (fast)
    try:
        from scipy.spatial import cKDTree
    except ImportError as e:
        raise SystemExit(
            "scipy is required for KDTree fallback.\n"
            "Install: pip install scipy\n"
            "or: mamba install scipy"
        ) from e

    tile_xy = np.column_stack([tiles.geometry.x.to_numpy(), tiles.geometry.y.to_numpy()])
    sub_xy = np.column_stack([subs.geometry.x.to_numpy(), subs.geometry.y.to_numpy()])

    tree = cKDTree(sub_xy)
    dist, _idx = tree.query(tile_xy, k=1)
    return dist.astype(float)


def main():
    if not DATA_IN.exists():
        raise FileNotFoundError(f"Missing {DATA_IN}")

    df = pd.read_parquet(DATA_IN)
    print(f"[info] Loaded tiles: {len(df)} rows from {DATA_IN}")

    subs = load_substations()
    print(f"[info] Loaded substations: {len(subs)} rows")

    tiles_pts = build_tile_points(df)
    dist_m = nearest_distance_m(tiles_pts, subs)

    df = df.copy()
    df["dist_substation_m"] = dist_m
    df["dist_substation_km"] = df["dist_substation_m"] / 1000.0

    # quick sanity
    print("[info] dist_substation_m summary:")
    print(df["dist_substation_m"].describe(percentiles=[0.5, 0.9, 0.95, 0.99]))

    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DATA_OUT, index=False)
    print(f"[ok] Wrote {DATA_OUT}")


if __name__ == "__main__":
    main()
