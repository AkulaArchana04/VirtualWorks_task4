import os
import random

import numpy as np
import pandas as pd

STATE_NAMES = {
    "CA": ["CA", "California", " ca ", "CALIFORNIA"],
    "TX": ["TX", "Texas", " texas", "TEXAS"],
    "IL": ["IL", "Illinois", " illinois"],
    "IN": ["IN", "Indiana", "INDIANA"],
    "NY": ["NY", "New York", " new york "],
    "MA": ["MA", "Massachusetts", "massachusetts"],
    "PA": ["PA", "Pennsylvania", " pa "],
    "GA": ["GA", "Georgia", "georgia"],
    "FL": ["FL", "Florida", " florida "],
    "NC": ["NC", "North Carolina", "NORTH CAROLINA"],
    "WA": ["WA", "Washington", " washington "],
    "OR": ["OR", "Oregon", "oregon"],
    "OH": ["OH", "Ohio", "ohio"],
    "MI": ["MI", "Michigan", "michigan"],
    "AZ": ["AZ", "Arizona", "arizona"],
    "CO": ["CO", "Colorado", "colorado"],
    "NV": ["NV", "Nevada", "nevada"],
}

# High-demand expansion corridors (few nearby stores)
HIGH_DEMAND_ZIPS = {
    "90210": 25000,
    "90220": 24000,
    "90045": 22000,
    "92801": 18000,
    "75201": 21000,
    "77002": 23000,
    "78701": 19000,
    "78201": 17000,
    "60601": 20000,
    "46204": 16000,
    "48104": 15000,
    "89101": 14000,
}

# Moderate sales near existing store regions
NEAR_STORE_ZIPS = {
    "10001": 8000,
    "02108": 7500,
    "19101": 7000,
    "30303": 9000,
    "33130": 8500,
    "28202": 6500,
    "98101": 7800,
    "97205": 7200,
}

EXISTING_STORES = [
    (9001, "STORE", "10001", "NY", "Manhattan Flagship"),
    (9002, "STORE", "02108", "MA", "Boston Commons"),
    (9003, "STORE", "19101", "PA", "Philadelphia Center"),
    (9004, "STORE", "30303", "GA", "Atlanta Midtown"),
    (9005, "STORE", "33130", "MA", "Miami Beach"),  # messy state — cleaner fixes to FL
    (9006, "STORE", "28202", "NC", "Charlotte Uptown"),
    (9007, "STORE", "98101", "WA", "Seattle Pike"),
    (9008, "STORE", "97205", "OR", "Portland Pearl"),
]

STATE_ROLLUPS = [
    ("CA", 2000000, "$2M"),
    ("TX", 1800000, "1.8M"),
    ("IL", 950000, "$950K"),
    ("NY", 1200000, "1.2 million"),
    ("FL", 1100000, "$1.1M"),
]


def _messy_amount(base_amount: int) -> str:
    """Return sales amounts in inconsistent string formats."""
    formats = [
        str(base_amount),
        f"${base_amount:,}",
        f"${base_amount // 1000}K" if base_amount >= 1000 else str(base_amount),
        f"${base_amount / 1_000_000:.1f}M" if base_amount >= 1_000_000 else f"${base_amount // 1000}K",
        f" {base_amount} ",
        f"${base_amount:,}.00",
    ]
    return random.choice(formats)


def _messy_state(state: str) -> str:
    return random.choice(STATE_NAMES[state])


def _messy_zip(zip_code: str) -> str:
    variants = [zip_code, f" {zip_code}", f"{zip_code} ", zip_code[:3] + "-" + zip_code[3:]]
    return random.choice(variants)


def generate_messy_geospatial_data(output_path="raw_data.csv"):
    """Generates location-based sales and store records with messy formats."""
    random.seed(42)
    np.random.seed(42)

    rows = []
    record_id = 1

    for zip_code, base in HIGH_DEMAND_ZIPS.items():
        state = "CA" if zip_code.startswith(("90", "92")) else (
            "TX" if zip_code.startswith(("75", "77", "78", "79")) else (
                "IL" if zip_code.startswith("606") else (
                    "IN" if zip_code.startswith("462") else (
                        "MI" if zip_code.startswith("481") else "NV"
                    )
                )
            )
        )
        for _ in range(random.randint(3, 6)):
            amount = base + random.randint(-4000, 6000)
            rows.append(
                {
                    "record_id": record_id,
                    "record_type": random.choice(["sale", "SALE", " sale "]),
                    "zip_code": _messy_zip(zip_code),
                    "state": _messy_state(state),
                    "sales_amount": _messy_amount(max(amount, 5000)),
                    "store_name": np.nan,
                }
            )
            record_id += 1

    for zip_code, base in NEAR_STORE_ZIPS.items():
        state_map = {
            "10001": "NY", "02108": "MA", "19101": "PA", "30303": "GA",
            "33130": "FL", "28202": "NC", "98101": "WA", "97205": "OR",
        }
        state = state_map[zip_code]
        for _ in range(random.randint(2, 4)):
            amount = base + random.randint(-1500, 2500)
            rows.append(
                {
                    "record_id": record_id,
                    "record_type": "sale",
                    "zip_code": _messy_zip(zip_code),
                    "state": _messy_state(state),
                    "sales_amount": _messy_amount(amount),
                    "store_name": np.nan,
                }
            )
            record_id += 1

    for state, numeric_amount, messy_label in STATE_ROLLUPS:
        rows.append(
            {
                "record_id": record_id,
                "record_type": "state_rollup",
                "zip_code": np.nan,
                "state": _messy_state(state),
                "sales_amount": random.choice([messy_label, _messy_amount(numeric_amount)]),
                "store_name": np.nan,
            }
        )
        record_id += 1

    for store_id, record_type, zip_code, state, name in EXISTING_STORES:
        rows.append(
            {
                "record_id": store_id,
                "record_type": record_type,
                "zip_code": _messy_zip(zip_code),
                "state": _messy_state(state if store_id != 9005 else "FL"),
                "sales_amount": np.nan,
                "store_name": name,
            }
        )

    df = pd.DataFrame(rows)

    # Inject duplicates and missing values
    df = pd.concat([df, df.iloc[[0, 5, 12]].copy()], ignore_index=True)
    df.loc[df.sample(frac=0.04, random_state=42).index, "sales_amount"] = np.nan
    df.loc[df.sample(frac=0.03, random_state=7).index, "zip_code"] = np.nan

    df.to_csv(output_path, index=False)
    print(f"Sample messy geospatial data generated at: {os.path.abspath(output_path)}")


if __name__ == "__main__":
    generate_messy_geospatial_data()
