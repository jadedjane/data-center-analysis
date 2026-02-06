import os
import re
from pathlib import Path
import pandas as pd

COUNTY_FILE = "data/tiger_counties_2025/tl_2025_us_county.shp"

DATA_DIR = Path("data")

TERRITORIES = {"PR", "GU", "VI", "AS", "MP"}

def sniff_delimiter(path: Path) -> str:
    # Simple delimiter guess based on first line
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        line = f.readline()
    if "|" in line:
        return "|"
    if "\t" in line:
        return "\t"
    return ","

def pick_candidate_file() -> Path:
    """
    Heuristic: pick a file in data/ that looks like a county reference table.
    Prefer names that include 'county' and/or 'tl_' (TIGER/Line).
    """
    files = []
    for ext in ("*.csv", "*.txt"):
        files.extend(DATA_DIR.glob(ext))

    if not files:
        raise FileNotFoundError("No .csv or .txt files found in data/. Put your county universe file there.")

    # Score candidates
    def score(p: Path) -> int:
        name = p.name.lower()
        s = 0
        if "county" in name: s += 5
        if "tl_" in name: s += 3
        if "us_" in name or "national" in name: s += 2
        if "adjacency" in name: s -= 10
        if "im3" in name: s -= 10
        if "features" in name or "labels" in name: s -= 10
        return s

    files_sorted = sorted(files, key=score, reverse=True)
    best = files_sorted[0]
    print(f"[info] Auto-selected county file: {best}")
    return best

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df

def find_col(df: pd.DataFrame, options: list[str]) -> str:
    cols = {c.lower(): c for c in df.columns}
    for opt in options:
        if opt.lower() in cols:
            return cols[opt.lower()]
    return ""

def build_universe(county_path: Path) -> pd.DataFrame:
    suffix = county_path.suffix.lower()

    if suffix == ".shp":
        import geopandas as gpd

        # STATEFP -> state abbreviation mapping (covers DC and territories too)
        STATEFP_TO_ABB = {
            "01":"AL","02":"AK","04":"AZ","05":"AR","06":"CA","08":"CO","09":"CT","10":"DE","11":"DC","12":"FL",
            "13":"GA","15":"HI","16":"ID","17":"IL","18":"IN","19":"IA","20":"KS","21":"KY","22":"LA","23":"ME",
            "24":"MD","25":"MA","26":"MI","27":"MN","28":"MS","29":"MO","30":"MT","31":"NE","32":"NV","33":"NH",
            "34":"NJ","35":"NM","36":"NY","37":"NC","38":"ND","39":"OH","40":"OK","41":"OR","42":"PA","44":"RI",
            "45":"SC","46":"SD","47":"TN","48":"TX","49":"UT","50":"VT","51":"VA","53":"WA","54":"WV","55":"WI",
            "56":"WY",
            # territories (will be dropped by TERRITORIES filter later)
            "60":"AS","66":"GU","69":"MP","72":"PR","78":"VI",
        }

        gdf = gpd.read_file(county_path)

        # TIGER counties: expect STATEFP, COUNTYFP, NAME
        gdf["STATEFP"] = gdf["STATEFP"].astype(str).str.zfill(2)
        gdf["COUNTYFP"] = gdf["COUNTYFP"].astype(str).str.zfill(3)

        out = pd.DataFrame({
            "county_geoid": gdf["STATEFP"] + gdf["COUNTYFP"],
            "state_abb": gdf["STATEFP"].map(STATEFP_TO_ABB),
            "county_name": gdf["NAME"],
        })

        # Normalize + drop territories
        out["county_geoid"] = out["county_geoid"].astype(str).str.zfill(5)
        out["state_abb"] = out["state_abb"].astype(str).str.upper().str.strip()
        out = out[~out["state_abb"].isin(TERRITORIES)].copy()

        return out.drop_duplicates("county_geoid").sort_values("county_geoid").reset_index(drop=True)

    delim = sniff_delimiter(county_path)

    # Try normal read
    df = pd.read_csv(county_path, sep=delim, dtype=str)

    df = normalize_columns(df)

    # Common column variants across TIGER/Line and related products
    statefp = find_col(df, ["STATEFP", "STATEFP20", "STATEFP24", "STATE_FIPS", "STATE"])
    countyfp = find_col(df, ["COUNTYFP", "COUNTYFP20", "COUNTYFP24", "COUNTY_FIPS", "COUNTY"])
    stusps = find_col(df, ["STUSPS", "STATEAB", "STATE_ABB", "STATE_ABBR", "STUSPS20", "STUSPS24"])

    # If STUSPS is missing, sometimes there is "STATE_NAME" + we can map later; but we prefer STUSPS.
    if not statefp or not countyfp:
        raise ValueError(
            f"Could not find STATEFP/COUNTYFP columns in {county_path.name}. "
            f"Columns: {df.columns.tolist()}"
        )

    df["STATEFP_norm"] = df[statefp].astype(str).str.zfill(2)
    df["COUNTYFP_norm"] = df[countyfp].astype(str).str.zfill(3)
    df["county_geoid"] = df["STATEFP_norm"] + df["COUNTYFP_norm"]

    if stusps:
        df["state_abb"] = df[stusps].astype(str).str.strip()
    else:
        # Fallback: if no STUSPS, try to infer from a column that looks like state postal code
        # Search for a 2-letter uppercase column
        guess = ""
        for c in df.columns:
            if re.search(r"stusps|state_abb|stateabbr|stateab", c.lower()):
                guess = c
                break
        if guess:
            df["state_abb"] = df[guess].astype(str).str.strip()
        else:
            raise ValueError(
                f"Missing STUSPS/state abbreviation column in {county_path.name}. "
                "Download a Census/TIGER county file that includes STUSPS."
            )

    out = df[["county_geoid", "state_abb"]].drop_duplicates()

    # Drop territories (model scope)
    out = out[~out["state_abb"].isin(TERRITORIES)].copy()

    # Ensure proper format
    out["county_geoid"] = out["county_geoid"].astype(str).str.zfill(5)
    out["state_abb"] = out["state_abb"].astype(str).str.upper().str.strip()

    return out

def main():
    # Required inputs
    labels_path = DATA_DIR / "labels_county_geoid.csv"
    energy_path = DATA_DIR / "electricity_price_state_latest.csv"

    if not labels_path.exists():
        raise FileNotFoundError("Missing data/labels_county_geoid.csv (your canonical labels file).")
    if not energy_path.exists():
        raise FileNotFoundError("Missing data/electricity_price_state_latest.csv")

    county_path = Path(COUNTY_FILE)
    print(f"[info] Using county file: {county_path}")

    universe = build_universe(county_path)
    print("[info] Universe counties:", len(universe))
    print("[info] Universe sample:", universe.head().to_dict(orient="records"))

    labels = pd.read_csv(labels_path, dtype={"county_geoid": str})
    labels["county_geoid"] = labels["county_geoid"].astype(str).str.zfill(5)
    labels["state_abb"] = labels["state_abb"].astype(str).str.upper().str.strip()

    # Merge positives into universe; fill missing as negatives
    df = universe.merge(labels, on=["county_geoid", "state_abb"], how="left")

    for col in ["n_datacenters", "n_buildings", "n_campuses", "dc_present"]:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)
        else:
            # If labels schema differs, fail loudly
            raise ValueError(f"Expected column '{col}' in labels_county_geoid.csv")

    energy = pd.read_csv(energy_path)
    energy["state_abb"] = energy["state_abb"].astype(str).str.upper().str.strip()

    df = df.merge(energy[["state_abb", "elec_price_cents_kwh"]], on="state_abb", how="left")

    # Handle any missing elec price (e.g., DC absent in sheet) by median imputation
    missing = df["elec_price_cents_kwh"].isna().sum()
    if missing:
        med = df["elec_price_cents_kwh"].median()
        df["elec_price_cents_kwh"] = df["elec_price_cents_kwh"].fillna(med)
        print(f"[warn] Filled {missing} missing elec_price_cents_kwh with median={med:.2f}")

    print("[info] Final rows:", len(df))
    print("[info] Positives:", int(df["dc_present"].sum()))
    print("[info] Negatives:", int((df["dc_present"] == 0).sum()))

    out_path = DATA_DIR / "features_county_universe_v1.csv"
    df.to_csv(out_path, index=False)
    print(f"[info] Wrote {out_path}")

if __name__ == "__main__":
    main()
