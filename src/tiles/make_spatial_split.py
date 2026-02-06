import pandas as pd

TEST_STATES = {"VA", "NJ", "OR", "GA"}

df = pd.read_parquet("data/tiles/tile_table_conus.parquet")

df["split"] = "train"
df.loc[df["state_abb"].isin(TEST_STATES), "split"] = "test"

print(df["split"].value_counts())
print("Test positives:", df.loc[df["split"]=="test", "y"].sum())
print("Train positives:", df.loc[df["split"]=="train", "y"].sum())

df.to_parquet("data/tiles/tile_table_conus_split.parquet", index=False)
