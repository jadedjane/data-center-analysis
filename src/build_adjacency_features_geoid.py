import pandas as pd

# Load county features (universe) + adjacency
features = pd.read_csv(
    "data/features_county_universe_v1.csv",
    dtype={"county_geoid": str}
)
features["county_geoid"] = features["county_geoid"].str.zfill(5)

adj = pd.read_csv(
    "data/county_adjacency_2025.txt",
    sep="|",
    header=None,
    dtype=str
)

# Drop header row if present (file sometimes includes it as first row)
if adj.iloc[0, 0] == "County Name":
    adj = adj.iloc[1:].copy()

adj.columns = ["county_name", "county_geoid", "neighbor_name", "neighbor_geoid", "shared_boundary_m"]
adj = adj.dropna(subset=["county_geoid", "neighbor_geoid"])

adj["county_geoid"] = adj["county_geoid"].str.zfill(5)
adj["neighbor_geoid"] = adj["neighbor_geoid"].str.zfill(5)
adj["shared_boundary_m"] = pd.to_numeric(adj["shared_boundary_m"], errors="coerce")

# Keep only valid 5-digit numeric GEOIDs
adj = adj[adj["county_geoid"].str.fullmatch(r"\d{5}").fillna(False)]
mask = adj["neighbor_geoid"].astype(str).str.fullmatch(r"\d{5}").fillna(False).astype(bool)
adj = adj[mask]

# Build neighbor lookup (rename key to avoid _x/_y suffix mess)
lookup = (
    features[["county_geoid", "dc_present", "elec_price_cents_kwh"]]
    .rename(columns={"county_geoid": "neighbor_geoid",
                     "dc_present": "neighbor_dc_present",
                     "elec_price_cents_kwh": "neighbor_elec_price"})
)

# Join neighbor attributes onto edges
adj2 = adj.merge(
    lookup,
    on="neighbor_geoid",
    how="left"
)

# Aggregate neighbor features per focal county
neighbor_feats = (
    adj2.groupby("county_geoid", as_index=False)
        .agg(
            n_neighbors=("neighbor_geoid", "nunique"),
            neighbor_dc_share=("neighbor_dc_present", "mean"),
            mean_neighbor_elec_price=("neighbor_elec_price", "mean"),
            total_shared_boundary_m=("shared_boundary_m", "sum"),
        )
)

# Merge back into main table and fill missing adjacency
final = features.merge(neighbor_feats, on="county_geoid", how="left")

final["n_neighbors"] = final["n_neighbors"].fillna(0).astype(int)

# If a county has neighbors but neighbor labels/prices are missing (should be rare), keep NaN for inspection.
# Optionally, you can fill with statewide mean later, but do NOT silently fill right now.

final.to_csv("data/features_county_universe_v2.csv", index=False)
print("Wrote data/features_county_universe_v2.csv")
print(final[["county_geoid", "n_neighbors", "neighbor_dc_share", "mean_neighbor_elec_price"]].head(10))
