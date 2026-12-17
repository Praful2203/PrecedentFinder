"""Phase 4: Semantic + metadata retrieval from persistent ChromaDB."""

import os
import re
from typing import Any
import chromadb
import pandas as pd
from fastembed import TextEmbedding

def _resolve_path(rel_path: str) -> str:
    """Resolve path case-insensitively for Linux/Render (Data/ vs data/)."""
    if os.path.exists(rel_path):
        return rel_path
    alt = rel_path.replace("data/", "Data/").replace("data\\", "Data\\")
    if os.path.exists(alt):
        return alt
    return rel_path


CHROMA_DIR = _resolve_path(os.path.join("data", "chroma"))
COLLECTION_NAME = "bail_judgments"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
FASTEMBED_CACHE = _resolve_path(os.path.join("data", "fastembed_cache"))
CLEANED_CSV = _resolve_path(os.path.join("data", "processed", "indian_bail_judgments_cleaned.csv"))


def extract_filters(query: str) -> dict[str, Any]:
    """Extract structured metadata filters from a natural language legal query."""
    q = query.lower()
    filters: dict[str, Any] = {}

    if "anticipatory bail" in q or "anticipatory" in q:
        filters["bail_type"] = "Anticipatory"
    elif "regular bail" in q:
        filters["bail_type"] = "Regular"
    elif "interim bail" in q:
        filters["bail_type"] = "Interim"

    if "no previous criminal record" in q or "no prior criminal" in q or "first-time offender" in q:
        filters["prior_cases"] = "No"

    if "bail granted" in q or "was granted" in q:
        filters["bail_outcome"] = "Granted"
    elif "bail rejected" in q or "was rejected" in q:
        filters["bail_outcome"] = "Rejected"

    year_match = re.search(r"\b(19\d{2}|20\d{2})\b", q)
    if year_match:
        filters["year"] = year_match.group(1)

    return filters


def build_where_clause(filters: dict[str, Any]) -> dict[str, Any] | None:
    if not filters:
        return None
    clauses = [{k: {"$in": list(v)}} if isinstance(v, (list, tuple, set)) else {k: v} for k, v in filters.items()]
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class BailRetriever:
    def __init__(self) -> None:
        self.embedder = TextEmbedding(model_name=MODEL_NAME, cache_dir=FASTEMBED_CACHE)
        self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.collection = self.client.get_collection(name=COLLECTION_NAME)
        self.df = pd.read_csv(CLEANED_CSV, dtype=str, keep_default_na=False).set_index("case_id")

    def search(self, query: str, top_k: int = 3, min_similarity: float = 0.45) -> list[dict[str, Any]]:
        return self.search_with_filters(query, extract_filters(query), top_k=top_k, min_similarity=min_similarity)

    def search_with_filters(
        self,
        query: str,
        filters: dict[str, Any] | None,
        top_k: int = 3,
        min_similarity: float = 0.45,
    ) -> list[dict[str, Any]]:
        """Vector search with explicit metadata filters (used by the agentic retriever)."""
        where = build_where_clause(filters or {})
        q_vec = next(self.embedder.embed([query])).tolist()

        results = self.collection.query(
            query_embeddings=[q_vec],
            n_results=top_k,
            where=where,
        )

        hits: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        for cid, dist, doc, meta in zip(ids, distances, documents, metadatas):
            if cid in seen_ids or cid not in self.df.index:
                continue
            sim = round(1.0 - float(dist), 4)
            if sim < min_similarity:
                continue
            seen_ids.add(cid)
            row = self.df.loc[cid]
            hits.append(
                {
                    "case_id": cid,
                    "similarity": sim,
                    "case_title": row["case_title"],
                    "court": row["court"],
                    "date": row["date"],
                    "year": meta.get("year", "Unknown"),
                    "bail_type": row["bail_type"],
                    "crime_type": row["crime_type"],
                    "ipc_sections": row["ipc_sections"],
                    "special_laws": row["special_laws"],
                    "prior_cases": row["prior_cases"],
                    "bail_outcome": row["bail_outcome"],
                    "source_filename": row["source_filename"],
                    "document": doc,
                }
            )
        return hits


if __name__ == "__main__":
    retriever = BailRetriever()
    test_queries = [
        "Anticipatory bail in a dowry harassment case where the accused has no previous criminal record",
        "Regular bail cases involving cybercrime",
        "Bail judgments involving cheating or fraud where bail was rejected",
    ]
    for q in test_queries:
        print(f"\n=== Query: {q} ===")
        print(f"Extracted filters: {extract_filters(q)}")
        res = retriever.search(q, top_k=5)
        if not res:
            print("  No matching judgments found.")
        for i, item in enumerate(res, 1):
            print(
                f"  {i}. case_id={item['case_id']} | sim={item['similarity']} | "
                f"{item['court']} ({item['year']}) | {item['bail_type']} | "
                f"{item['crime_type']} | prior={item['prior_cases']} | Outcome={item['bail_outcome']}"
            )
