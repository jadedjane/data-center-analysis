from pathlib import Path
import geopandas as gpd
import pyrosm

IN_PBF = "data/roads/roads_major.osm.pbf"
OUT_PARQUET = "data/roads/roads_major.parquet"
OUT_GEOJSON = "data/roads/roads_major.geojson"

MAJOR = ["motorway", "trunk", "primary", "secondary"]

def main():
    osm = pyrosm.OSM(str(IN_PBF))

    gdf = osm.get_data_by_custom_criteria(
        custom_filter={"highway": MAJOR},
        filter_type="keep",
        keep_nodes=False,
        keep_ways=True,
        keep_relations=False,
    )

    if gdf is None or len(gdf) == 0:
        raise RuntimeError("No roads extracted (unexpected).")

    gdf = gdf[gdf.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()

    keep = [c for c in ["highway", "name", "geometry"] if c in gdf.columns]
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
