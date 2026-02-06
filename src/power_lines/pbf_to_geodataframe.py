from pathlib import Path
import geopandas as gpd
import pyrosm

IN_PBF = "data/power_lines/power_lines.osm.pbf"
OUT_PARQUET = "data/power_lines/power_lines.parquet"
OUT_GEOJSON = "data/power_lines/power_lines.geojson"

def main():
    osm = pyrosm.OSM(str(IN_PBF))

    # Ways with power=line or minor_line
    gdf = osm.get_data_by_custom_criteria(
        custom_filter={"power": ["line", "minor_line"]},
        filter_type="keep",
        keep_nodes=False,
        keep_ways=True,
        keep_relations=False,
    )

    if gdf is None or len(gdf) == 0:
        raise RuntimeError("No power lines extracted (unexpected).")

    # Keep only linear geometries
    gdf = gdf[gdf.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()

    # Minimal columns
    keep = [c for c in ["power", "voltage", "name", "geometry"] if c in gdf.columns]
    gdf = gdf[keep].copy()

    Path(OUT_PARQUET).parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(OUT_PARQUET, index=False)
    gdf.to_file(OUT_GEOJSON, driver="GeoJSON")

    print(f"[ok] Wrote {OUT_PARQUET}")
    print(f"[ok] Wrote {OUT_GEOJSON}")
    print("Rows:", len(gdf))
    print(gdf.head(10))

if __name__ == "__main__":
    main()
