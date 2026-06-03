import re

import numpy as np
import pandas as pd

STATE_ALIASES = {
    "california": "CA",
    "texas": "TX",
    "illinois": "IL",
    "indiana": "IN",
    "new york": "NY",
    "massachusetts": "MA",
    "pennsylvania": "PA",
    "georgia": "GA",
    "florida": "FL",
    "north carolina": "NC",
    "washington": "WA",
    "oregon": "OR",
    "ohio": "OH",
    "michigan": "MI",
    "arizona": "AZ",
    "colorado": "CO",
    "nevada": "NV",
}

ZIP_STATE_HINTS = {
    "10001": "NY",
    "02108": "MA",
    "19101": "PA",
    "30303": "GA",
    "33130": "FL",
    "28202": "NC",
    "98101": "WA",
    "97205": "OR",
    "90210": "CA",
    "90220": "CA",
    "90045": "CA",
    "92801": "CA",
    "75201": "TX",
    "77002": "TX",
    "78701": "TX",
    "78201": "TX",
    "60601": "IL",
    "46204": "IN",
    "48104": "MI",
    "89101": "NV",
}


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Applies cleaning steps to geospatial sales and store records."""
    print("Starting geospatial data cleaning...")
    df = deduplicate(df)
    df = standardize_record_types(df)
    df = standardize_strings(df, ["store_name"])
    df = standardize_states(df)
    df = standardize_zip_codes(df)
    df = standardize_sales_amounts(df)
    df = handle_missing_values(df)
    print("Geospatial data cleaning completed.")
    return df


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    initial = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.drop_duplicates(subset=["record_id"], keep="first").reset_index(drop=True)
    print(f"Deduplication: Removed {initial - len(df)} duplicate entries.")
    return df


def standardize_record_types(df: pd.DataFrame) -> pd.DataFrame:
    df["record_type"] = (
        df["record_type"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({"store": "store", "sale": "sale", "state_rollup": "state_rollup"})
    )
    print("Record Type Standardization: Normalized sale/store/state_rollup labels.")
    return df


def standardize_strings(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = df[col].replace(["nan", "None", "NaN"], np.nan)
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace({"nan": np.nan, "None": np.nan})
    print(f"String Standardization: Cleaned columns {columns}.")
    return df


def standardize_states(df: pd.DataFrame) -> pd.DataFrame:
    df["state"] = df["state"].astype(str).str.strip()
    normalized = df["state"].str.lower().map(STATE_ALIASES)
    df["state"] = normalized.fillna(df["state"].str.upper().str[:2])
    print("State Standardization: Converted state names to two-letter codes.")
    return df


def standardize_zip_codes(df: pd.DataFrame) -> pd.DataFrame:
    if "zip_code" not in df.columns:
        return df

    cleaned = []
    for value in df["zip_code"]:
        if pd.isna(value) or str(value).strip().lower() in {"nan", "none", ""}:
            cleaned.append(np.nan)
            continue
        digits = re.sub(r"\D", "", str(value))
        cleaned.append(digits[:5].zfill(5) if digits else np.nan)

    df["zip_code"] = cleaned

    # Correct state from ZIP when state/zip mismatch (e.g., Miami store tagged MA)
    for idx, row in df.iterrows():
        zip_code = row.get("zip_code")
        if pd.notna(zip_code) and zip_code in ZIP_STATE_HINTS:
            df.at[idx, "state"] = ZIP_STATE_HINTS[zip_code]

    print("ZIP Standardization: Normalized ZIP codes to 5-digit format.")
    return df


def _parse_sales_value(raw_value) -> float:
    if pd.isna(raw_value):
        return np.nan

    text = str(raw_value).strip().lower().replace(",", "").replace("$", "")
    if not text or text in {"nan", "none", "n/a"}:
        return np.nan

    multiplier = 1.0
    if "million" in text:
        text = text.replace("million", "").strip()
        multiplier = 1_000_000
    elif text.endswith("m"):
        text = text[:-1]
        multiplier = 1_000_000
    elif text.endswith("k"):
        text = text[:-1]
        multiplier = 1_000

    return float(text) * multiplier


def standardize_sales_amounts(df: pd.DataFrame) -> pd.DataFrame:
    df["sales_amount"] = df["sales_amount"].apply(_parse_sales_value)
    print("Sales Standardization: Parsed currency strings to numeric values.")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.replace(["NaN", "N/A", "nan", "none", "None", ""], np.nan)

    sale_mask = df["record_type"].isin(["sale", "state_rollup"])
    zip_sale_mask = df["record_type"] == "sale"
    df.loc[sale_mask, "sales_amount"] = df.loc[sale_mask, "sales_amount"].fillna(
        df.loc[sale_mask, "sales_amount"].median()
    )
    df = df[~((zip_sale_mask) & (df["zip_code"].isna()))].reset_index(drop=True)

    store_mask = df["record_type"] == "store"
    df.loc[store_mask, "store_name"] = df.loc[store_mask, "store_name"].fillna("Unnamed Store")

    print("Missing Values: Imputed sale amounts and store names where needed.")
    return df


if __name__ == "__main__":
    if __import__("os").path.exists("raw_data.csv"):
        clean_data(pd.read_csv("raw_data.csv")).to_csv("cleaned_preview.csv", index=False)
