import pandas as pd

# Load labels
labels = pd.read_csv("data/labels_county.csv")

# --- Placeholder feature tables ---
# These will be replaced as you download datasets

climate = pd.DataFrame({
    "county_id": [],
    "cdd": []
})

energy = pd.DataFrame({
    "state_id": [],
    "elec_price": []
})

population = pd.DataFrame({
    "county_id": [],
    "population": [],
    "pop_density": []
})

# --- Merge pipeline ---
df = labels.copy()

df = df.merge(climate, on="county_id", how="left")
df = df.merge(population, on="county_id", how="left")

# Energy often only available at state level
df = df.merge(energy, on="state_id", how="left")

print(df.head())
print("Rows:", len(df))

df.to_csv("data/features_county.csv", index=False)
