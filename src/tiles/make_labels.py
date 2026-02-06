# src/tiles/make_labels.py
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

TILES_PATH = Path("data/tiles/tile_index.parquet")
IM3_PATH = Path("data/im3_datacenters.csv")
OUT_PATH = Path("data/tiles/tile_labels.parquet")


def main():
    if not TILES_PATH.exists():
        raise FileNotFoundError(f"Missing {TILES_PATH}. Run make_grid.py first.")
    if not IM3_PATH.exists():
        raise FileNotFoundError(f"Missing {IM3_PATH}.")

    tiles = gpd.read_parquet(TILES_PATH)

    im3 = pd.read_csv(IM3_PATH)
    im3 = im3.dropna(subset=["lon", "lat"]).copy()

    # points in WGS84
    gdf = gpd.GeoDataFrame(
        im3,
        geometry=[Point(xy) for xy in zip(im3["lon"], im3["lat"])],
        crs="EPSG:4326",
    ).to_crs("EPSG:5070")

    # spatial join: which tile contains which point
    joined = gpd.sjoin(
        gdf[["id", "type", "geometry"]],
        tiles[["tile_id", "geometry"]],
        how="inner",
        predicate="within",
    )

    counts = joined.groupby("tile_id").size().reset_index(name="n_dc")
    counts["y"] = 1

    # create full label table (all tiles)
    out = tiles[["tile_id"]].merge(counts, on="tile_id", how="left")
    out["n_dc"] = out["n_dc"].fillna(0).astype(int)
    out["y"] = out["y"].fillna(0).astype(int)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)

    print(f"[ok] Wrote {OUT_PATH}")
    print("Tiles:", len(out))
    print("Positives:", int(out["y"].sum()))
    print(out.head())


if __name__ == "__main__":
    main()
