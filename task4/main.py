import os

import pandas as pd

import cleaner
import data_generator
import geospatial
import validator


def run_expansion_pipeline(
    raw_file="raw_data.csv",
    cleaned_file="cleaned_data.csv",
    error_file="validation_errors.csv",
    dashboard_file="dashboard.html",
):
    """Orchestrates the geospatial expansion analysis pipeline."""
    print("==================================================")
    print("GEOSPATIAL EXPANSION ANALYSIS PIPELINE")
    print("==================================================")

    data_generator.generate_messy_geospatial_data(raw_file)
    if not os.path.exists(raw_file):
        print(f"Error: Raw file '{raw_file}' could not be generated.")
        return

    print(f"\n[Step 1] Loading raw location data from '{raw_file}'...")
    df_raw = pd.read_csv(raw_file)
    print(f"Loaded {len(df_raw)} records.")

    print("\n[Step 2] Cleaning and standardizing sales/store records...")
    df_cleaned = cleaner.clean_data(df_raw)
    print(f"Cleaned dataset: {len(df_cleaned)} records.")

    print("\n[Step 3] Running structural validation...")
    df_validated, errors = validator.validate_df(df_cleaned)
    print(f"Validated dataset: {len(df_validated)} records.")

    if errors:
        pd.DataFrame(errors).to_csv(error_file, index=False)
        print(f"Validation errors saved to '{error_file}'.")
    else:
        if os.path.exists(error_file):
            os.remove(error_file)
        print("Zero structural validation errors.")

    df_validated.to_csv(cleaned_file, index=False)
    print(f"Cleaned data saved to '{cleaned_file}'.")

    print("\n[Step 4] Analyzing geospatial demand and building dashboard...")
    geospatial.analyze_expansion(df_validated, dashboard_file)

    print("\n==================================================")
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"Dashboard: {os.path.abspath(dashboard_file)}")
    print(f"Clean Data: {os.path.abspath(cleaned_file)}")
    print("==================================================")


if __name__ == "__main__":
    run_expansion_pipeline()
