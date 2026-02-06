import pandas as pd

# Load IM3 dataset
df = pd.read_csv("data/im3_datacenters.csv")

# Sanity check
print("Rows:", len(df))
print("Unique facilities:", df["id"].nunique())
print("Counties:", df["county_id"].nunique())

# Deduplicate by county + facility
df_unique = df.drop_duplicates(subset=["county_id", "id"])

# Aggregate to county level
county_labels = (
    df_unique
    .groupby("county_id")
    .agg(
        n_datacenters=("id", "nunique"),
        n_buildings=("type", lambda x: (x == "building").sum()),
        n_campuses=("type", lambda x: (x == "campus").sum()),
    )
    .reset_index()
)

# Binary target
county_labels["dc_present"] = (county_labels["n_datacenters"] > 0).astype(int)

# Save
county_labels.to_csv("data/labels_county.csv", index=False)

print(county_labels.head())
print("Positive counties:", county_labels["dc_present"].sum())
