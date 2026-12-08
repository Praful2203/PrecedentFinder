"""Phase 2: Whole-case structured chunking for Indian bail judgments."""

import json
import os
import pandas as pd

INPUT_CSV = os.path.join("data", "processed", "indian_bail_judgments_cleaned.csv")
OUTPUT_JSONL = os.path.join("data", "processed", "chunks.jsonl")

METADATA_FIELDS = [
    "case_id",
    "case_title",
    "court",
    "date",
    "bail_type",
    "crime_type",
    "ipc_sections",
    "special_laws",
    "prior_cases",
    "bail_outcome",
    "source_filename",
]


def build_chunk_text(row: pd.Series) -> str:
    """Combine key legal fields into a single structured text block."""
    parts = [
        f"Bail Type: {row['bail_type']}",
        f"Crime Category: {row['crime_type']}",
        f"IPC Sections: {row['ipc_sections']}",
        f"Special Laws: {row['special_laws']}",
        f"Prior Criminal Record: {row['prior_cases']}",
        f"Facts: {row['facts']}",
        f"Legal Issues: {row['legal_issues']}",
        f"Judgment Reasoning: {row['judgment_reason']}",
        f"Summary: {row['summary']}",
    ]
    return "\n".join(parts)


def create_chunks() -> list[dict]:
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
    chunks = []

    for _, row in df.iterrows():
        metadata = {field: row[field] for field in METADATA_FIELDS if field in row}
        # Extract 4-digit year if available for filtering
        date_val = str(row.get("date", "Unknown"))
        metadata["year"] = date_val[:4] if len(date_val) >= 4 and date_val[:4].isdigit() else "Unknown"

        chunk = {
            "id": str(row["case_id"]),
            "text": build_chunk_text(row),
            "metadata": metadata,
        }
        chunks.append(chunk)

    os.makedirs(os.path.dirname(OUTPUT_JSONL), exist_ok=True)
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    return chunks


if __name__ == "__main__":
    all_chunks = create_chunks()
    print(f"Saved {len(all_chunks)} chunks to {OUTPUT_JSONL}")
    for i in range(min(2, len(all_chunks))):
        print(f"\n--- Sample Chunk {i + 1} ---")
        print(json.dumps(all_chunks[i], indent=2, ensure_ascii=False))
