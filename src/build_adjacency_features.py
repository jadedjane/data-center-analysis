# src/build_adjacency_features.py
import pandas as pd

# Load data
features = pd.read_csv("data/features_county_geoid_v1.csv", dtype={"county_geoid": str})

adj = pd.read_csv(
    "data/county_adjacency_2025.txt",
    sep="|",
    header=None,
    dtype=str
)
adj.columns = ["county_name", "county_geoid", "neighbor_name", "neighbor_id", "shared_boundary_m"]
adj["shared_boundary_m"] = pd.to_numeric(adj["shared_boundary_m"], errors="coerce")

# Canonicalize county IDs + electricity column
features["county_geoid"] = features["county_geoid"].astype(str).str.zfill(5)

# Pick one electricity column and drop duplicates
if "elec_price_cents_kwh" not in features.columns:
    if "elec_price_cents_kwh_x" in features.columns:
        features = features.rename(columns={"elec_price_cents_kwh_x": "elec_price_cents_kwh"})
features = features.drop(columns=["elec_price_cents_kwh_y"], errors="ignore")

# Keep only what we need for neighbor lookup
features_lookup = features[["county_geoid", "dc_present", "elec_price_cents_kwh"]].copy()


# Clean adjacency GEOIDs
adj["county_geoid"] = adj["county_geoid"].astype(str).str.zfill(5)
adj["neighbor_id"] = adj["neighbor_id"].astype(str).str.zfill(5)

# Keep only valid 5-digit numeric GEOIDs (filters out state summary / junk rows)
adj = adj[adj["county_geoid"].str.fullmatch(r"\d{5}") == True]
adj = adj[adj["neighbor_id"].str.fullmatch(r"\d{5}") == True]

# Join neighbor attributes
# Rename focal county id so it never collides with lookup county_id
adj = adj.rename(columns={"county_geoid": "focal_county_id"})

adj = adj.merge(
    features_lookup,
    left_on="neighbor_id",
    right_on="county_geoid",
    how="left",
)

# Aggregate neighbor features per focal county
neighbor_feats = (
    adj.groupby("focal_county_id")
      .agg(
          n_neighbors=("neighbor_id", "nunique"),
          neighbor_dc_share=("dc_present", "mean"),
          mean_neighbor_elec_price=("elec_price_cents_kwh", "mean"),
          total_shared_boundary_m=("shared_boundary_m", "sum"),
      )
      .reset_index()
      .rename(columns={"focal_county_id": "county_geoid"})
)

# Merge back into main feature table
final = features.merge(neighbor_feats, on="county_geoid", how="left")

# fill counties with no neighbors (rare) with zeros
final["n_neighbors"] = final["n_neighbors"].fillna(0).astype(int)

final.to_csv("data/features_county_v2.csv", index=False)
print("Wrote data/features_county_v2.csv")
print(final[["n_neighbors", "neighbor_dc_share", "mean_neighbor_elec_price", "total_shared_boundary_m"]].head())
