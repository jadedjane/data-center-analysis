from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
from pyrosm import OSM


IN_PBF = Path("data/substations/substations.osm.pbf")   # output from osmium tags-filter
OUT_PARQUET = Path("data/substations/substations.parquet")
OUT_GEOJSON = Path("data/substations/substations.geojson")


def main() -> None:
    if not IN_PBF.exists():
        raise FileNotFoundError(f"Missing input PBF: {IN_PBF}")

    # pyrosm expects a string filepath (not a Path object)
    osm = OSM(str(IN_PBF))

    # OSM tagging: power=substation
    custom_filter = {"power": ["substation"]}

    # Most substations are mapped as polygons (ways/relations), some as nodes.
    # get_data_by_custom_criteria is the most flexible extractor in pyrosm. :contentReference[oaicite:1]{index=1}
    gdf = osm.get_data_by_custom_criteria(
        custom_filter=custom_filter,
        filter_type="keep",
        keep_nodes=True,
        keep_ways=True,
        keep_relations=True,
        # Keep useful tags if present
        tags_as_columns=["power", "name", "substation", "voltage", "operator"],
        # Extra OSM attributes (ids etc.) can be helpful for dedup/debugging
        extra_attributes=["id", "timestamp", "version"],
    )

    if gdf is None or len(gdf) == 0:
        raise ValueError("No substations found. Check that the input PBF contains power=substation elements.")

    # Basic cleanup
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf.set_geometry("geometry")

    # Ensure CRS exists (pyrosm commonly returns WGS84)
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)

    # Save
    gdf.to_parquet(OUT_PARQUET, index=False)
    gdf.to_file(OUT_GEOJSON, driver="GeoJSON")

    print(f"[ok] Wrote {OUT_PARQUET}")
    print(f"[ok] Wrote {OUT_GEOJSON}")
    print("Rows:", len(gdf))
    print(gdf[["power", "name", "substation", "voltage"]].head(10))


if __name__ == "__main__":
    main()
