from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, model_validator

VALID_STATES = {
    "CA", "TX", "IL", "IN", "NY", "MA", "PA", "GA", "FL", "NC", "WA", "OR",
    "OH", "MI", "AZ", "CO", "NV",
}


class GeoRecord(BaseModel):
    """Pydantic model for validating geospatial sales and store records."""

    record_id: int = Field(..., gt=0)
    record_type: Literal["sale", "store", "state_rollup"]
    state: str = Field(..., min_length=2, max_length=2)
    zip_code: Optional[str] = Field(default=None, pattern=r"^\d{5}$")
    sales_amount: Optional[float] = Field(default=None, ge=0)
    store_name: Optional[str] = None

    @model_validator(mode="after")
    def validate_record_shape(self):
        if self.state.upper() not in VALID_STATES:
            raise ValueError(f"Unsupported state code: {self.state}")

        self.state = self.state.upper()

        if self.record_type == "store":
            if not self.store_name:
                raise ValueError("Store records require store_name.")
            if not self.zip_code:
                raise ValueError("Store records require zip_code.")
        elif self.record_type in {"sale", "state_rollup"}:
            if self.sales_amount is None:
                raise ValueError("Sale records require sales_amount.")
            if self.record_type == "sale" and not self.zip_code:
                raise ValueError("ZIP-level sale records require zip_code.")

        return self


def validate_df(df: pd.DataFrame):
    """Validates each row against the GeoRecord schema."""
    valid_records = []
    errors = []

    print("Starting validation process...")

    for index, row in df.iterrows():
        try:
            record_dict = row.to_dict()
            for key in ("zip_code", "store_name", "sales_amount"):
                if pd.isna(record_dict.get(key)):
                    record_dict[key] = None
            record = GeoRecord(**record_dict)
            valid_records.append(record.model_dump())
        except Exception as exc:
            errors.append({"row_index": index, "error": str(exc)})

    if errors:
        print(f"Validation: Found {len(errors)} records with structural errors.")
    else:
        print("Validation: All records conform to schema.")

    return pd.DataFrame(valid_records), errors
