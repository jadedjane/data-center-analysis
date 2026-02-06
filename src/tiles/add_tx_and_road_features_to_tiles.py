# src/tiles/add_tx_and_road_density_features_to_tiles.py
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box

TILES_IN = Path("data/tiles/tile_table_conus_split_v3.parquet")  # has dist_tx_m/dist_road_m already
TX_IN = Path("data/power_lines/power_lines.parquet")
ROADS_IN = Path("data/roads/roads_major.parquet")
OUT = Path("data/tiles/tile_table_conus_split_v4.parquet")

CRS_METRIC = "EPSG:5070"

# Tune if needed
CHUNK_SIZE = 150_000  # for roads; adjust if memory spikes


def _ensure_crs(gdf: gpd.GeoDataFrame, crs: str, name: str) -> gpd.GeoDataFrame:
    if gdf.crs is None:
        raise ValueError(f"{name} CRS is missing; cannot safely reproject.")
    if gdf.crs.to_string() != crs:
        gdf = gdf.to_crs(crs)
    return gdf


def _tiles_to_gdf(df: pd.DataFrame) -> gpd.GeoDataFrame:
    # Build tile polygons from bounds (already EPSG:5070 in your pipeline)
    required = {"tile_id", "x0", "y0", "x1", "y1"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Tiles missing columns: {missing}. Columns: {list(df.columns)}")

    geoms = [
        box(float(x0), float(y0), float(x1), float(y1))
        for x0, y0, x1, y1 in zip(df["x0"], df["y0"], df["x1"], df["y1"])
    ]
    tgdf = gpd.GeoDataFrame(df[["tile_id"]].copy(), geometry=geoms, crs=CRS_METRIC)
    return tgdf


def _clip_to_tiles_bbox(gdf: gpd.GeoDataFrame, tiles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    minx, miny, maxx, maxy = tiles.total_bounds
    # Fast bbox filter
    gdf = gdf.cx[minx:maxx, miny:maxy]
    return gdf


def _length_in_tiles(
    lines: gpd.GeoDataFrame,
    tiles: gpd.GeoDataFrame,
    chunk_size: int,
    label: str,
) -> pd.Series:
    """
    Returns a Series indexed by tile_id with summed intersection length (meters).
    """
    if len(lines) == 0:
        return pd.Series(dtype="float64")

    # Build spatial index on tiles once
    tiles_slim = tiles[["tile_id", "geometry"]].copy()

    # We'll accumulate per tile in a dict-like Series
    acc = pd.Series(0.0, index=tiles_slim["tile_id"].values, dtype="float64")

    n = len(lines)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = lines.iloc[start:end][["geometry"]].copy()
        chunk = chunk[chunk.geometry.notna() & (~chunk.geometry.is_empty)]

        if len(chunk) == 0:
            continue

        # Candidate matches by bbox (fast)
        joined = gpd.sjoin(chunk, tiles_slim, how="inner", predicate="intersects")

        if len(joined) == 0:
            continue

        # Compute intersection length for each matched pair
        # joined index: left geometry is joined.geometry; tile geometry can be accessed by tiles_slim.loc[tile_id]
        # We merge tile geometry onto joined to vectorize intersection
        joined = joined.join(
            tiles_slim.set_index("tile_id")[["geometry"]].rename(columns={"geometry": "tile_geom"}),
            on="tile_id",
            how="left",
        )

        # Intersection length (meters)
        # Use .apply for robustness across shapely versions; it is slower but reliable.
        # If this is too slow, we can switch to shapely 2.x vectorized ops later.
        inter_len = joined.apply(lambda r: r.geometry.intersection(r.tile_geom).length, axis=1)

        # Sum per tile
        sums = inter_len.groupby(joined["tile_id"]).sum()

        # Accumulate
        acc.loc[sums.index] += sums.values

        print(f"[info] {label}: processed {end}/{n} lines | matched pairs={len(joined)}")

    return acc


def main():
    if not TILES_IN.exists():
        raise FileNotFoundError(f"Missing {TILES_IN}")
    if not TX_IN.exists():
        raise FileNotFoundError(f"Missing {TX_IN}")
    if not ROADS_IN.exists():
        raise FileNotFoundError(f"Missing {ROADS_IN}")

    # Load base tile table (pandas)
    df = pd.read_parquet(TILES_IN)

    # Build tiles GeoDataFrame (EPSG:5070)
    tiles = _tiles_to_gdf(df)

    # Tile area (m^2) for density normalization
    tile_w = (df["x1"].astype(float) - df["x0"].astype(float)).iloc[0]
    tile_h = (df["y1"].astype(float) - df["y0"].astype(float)).iloc[0]
    tile_area_m2 = float(tile_w * tile_h)
    tile_area_km2 = tile_area_m2 / 1e6

    print(f"[info] Tiles: {len(df)} | tile area: {tile_area_km2:.2f} km^2")

    # Load lines as GeoDataFrames
    tx = gpd.read_parquet(TX_IN)
    roads = gpd.read_parquet(ROADS_IN)

    tx = _ensure_crs(tx, CRS_METRIC, "TX")
    roads = _ensure_crs(roads, CRS_METRIC, "ROADS")

    # Clip to tiles bbox for speed
    tx = _clip_to_tiles_bbox(tx, tiles)
    roads = _clip_to_tiles_bbox(roads, tiles)

    print(f"[info] TX rows (clipped): {len(tx)} | Roads rows (clipped): {len(roads)}")

    # Length sums in meters, per tile
    tx_len_m = _length_in_tiles(tx, tiles, chunk_size=min(CHUNK_SIZE, 80_000), label="TX")
    road_len_m = _length_in_tiles(roads, tiles, chunk_size=CHUNK_SIZE, label="ROADS")

    # Merge back
    df = df.copy()
    df["tx_len_m_in_tile"] = df["tile_id"].map(tx_len_m).fillna(0.0).astype("float32")
    df["road_len_m_in_tile"] = df["tile_id"].map(road_len_m).fillna(0.0).astype("float32")

    # Densities: km of line per km^2
    df["tx_density_km_per_km2"] = (df["tx_len_m_in_tile"] / 1000.0) / tile_area_km2
    df["road_density_km_per_km2"] = (df["road_len_m_in_tile"] / 1000.0) / tile_area_km2

    # Sanity summaries
    for c in ["tx_len_m_in_tile", "road_len_m_in_tile", "tx_density_km_per_km2", "road_density_km_per_km2"]:
        s = df[c]
        print(f"[info] {c}: min={s.min():.3f} | med={s.median():.3f} | p95={s.quantile(0.95):.3f} | max={s.max():.3f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"[ok] Wrote {OUT}")


if __name__ == "__main__":
    main()
