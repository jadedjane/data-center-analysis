# src/tiles/make_grid.py
from __future__ import annotations

import math
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box


OUT_PATH = Path("data/tiles/tile_index.parquet")

# CONUS-ish bbox in EPSG:5070 meters (approx);  can refine later.
#  can also compute bbox from a TIGER CONUS dissolve.
CONUS_BBOX_5070 = (-2400000, 250000, 2300000, 3170000)

TILE_SIZE_M = 10_000  # 10 km


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    xmin, ymin, xmax, ymax = CONUS_BBOX_5070

    n_cols = math.ceil((xmax - xmin) / TILE_SIZE_M)
    n_rows = math.ceil((ymax - ymin) / TILE_SIZE_M)

    rows = []
    tile_id = 0
    for r in range(n_rows):
        y0 = ymin + r * TILE_SIZE_M
        y1 = y0 + TILE_SIZE_M
        for c in range(n_cols):
            x0 = xmin + c * TILE_SIZE_M
            x1 = x0 + TILE_SIZE_M
            geom = box(x0, y0, x1, y1)
            rows.append(
                {
                    "tile_id": tile_id,
                    "row": r,
                    "col": c,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "geometry": geom,
                }
            )
            tile_id += 1

    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:5070")

    # Optional: clip to US landmass later (recommended), but MVP can keep bbox.
    gdf.to_parquet(OUT_PATH, index=False)
    print(f"[ok] Wrote {OUT_PATH}")
    print("Tiles:", len(gdf))
    print(gdf.head())


if __name__ == "__main__":
    main()
