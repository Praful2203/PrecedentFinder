"""Phase 1: Load, validate, anonymize, and clean the Indian bail judgments dataset."""

import os
import re
import pandas as pd

RAW_CSV_CANDIDATES = [
    os.path.join("data", "indian_bail_judgments.csv"),
    "indian_bail_judgments.csv",
]
PROCESSED_DIR = os.path.join("data", "processed")
OUTPUT_CSV = os.path.join(PROCESSED_DIR, "indian_bail_judgments_cleaned.csv")

TEXT_COLUMNS = ["facts", "legal_issues", "judgment_reason", "summary"]


def find_raw_csv() -> str:
    for path in RAW_CSV_CANDIDATES:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Could not find raw dataset in: {RAW_CSV_CANDIDATES}")


def anonymize_text(text: str, accused_name: str) -> str:
    """Remove accused_name occurrences from text fields."""
    if not text or text == "Unknown":
        return text
    if accused_name and accused_name != "Unknown":
        pattern = re.compile(re.escape(accused_name), re.IGNORECASE)
        text = pattern.sub("[REDACTED]", text)
    return text.strip()


def clean_dataset() -> pd.DataFrame:
    raw_path = find_raw_csv()
    df = pd.read_csv(raw_path, dtype=str, keep_default_na=False)

    # 1. Deduplicate by case_id
    if "case_id" in df.columns:
        df = df.drop_duplicates(subset=["case_id"], keep="first").reset_index(drop=True)

    # 2. Replace empty/whitespace-only values with 'Unknown'
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({"": "Unknown", "nan": "Unknown", "None": "Unknown", "N/A": "Unknown", "na": "Unknown"})

    # 3. Anonymize accused_name in text columns and redact accused_name column
    if "accused_name" in df.columns:
        for col in TEXT_COLUMNS:
            if col in df.columns:
                df[col] = df.apply(
                    lambda row: anonymize_text(row[col], row["accused_name"]),
                    axis=1,
                )
        df["accused_name"] = "[REDACTED]"

    # 4. Save to data/processed
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    cleaned_df = clean_dataset()
    print(f"Saved cleaned dataset to: {OUTPUT_CSV}")
    print(f"Row count: {len(cleaned_df)}")
    print(f"Column count: {len(cleaned_df.columns)}")
    print("\nSample rows (first 3):")
    sample_cols = ["case_id", "court", "date", "bail_type", "crime_type", "prior_cases", "bail_outcome"]
    print(cleaned_df[sample_cols].head(3).to_string(index=False))
