"""Phase 3: Embed chunks with FastEmbed (BAAI/bge-small-en-v1.5) and store in ChromaDB."""

import json
import os
import chromadb
from fastembed import TextEmbedding

CHUNKS_PATH = os.path.join("data", "processed", "chunks.jsonl")
CHROMA_DIR = os.path.join("data", "chroma")
COLLECTION_NAME = "bail_judgments"
MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_chunks(path: str) -> list[dict]:
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def build_vector_store() -> chromadb.Collection:
    chunks = load_chunks(CHUNKS_PATH)
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_PATH}")

    embedder = TextEmbedding(model_name=MODEL_NAME, cache_dir=os.path.join("data", "fastembed_cache"))
    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    print(f"Generating embeddings with {MODEL_NAME}...")
    embeddings = [vec.tolist() for vec in embedder.embed(texts)]

    os.makedirs(CHROMA_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Recreate collection cleanly if re-running offline ingestion
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 200
    for i in range(0, len(chunks), batch_size):
        collection.add(
            ids=ids[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size],
            documents=texts[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )

    print(f"Stored {collection.count()} vectors in {CHROMA_DIR} (collection: {COLLECTION_NAME})")
    return collection


def test_query(collection: chromadb.Collection, query: str, n_results: int = 3) -> None:
    embedder = TextEmbedding(model_name=MODEL_NAME, cache_dir=os.path.join("data", "fastembed_cache"))
    q_vec = next(embedder.embed([query])).tolist()
    results = collection.query(query_embeddings=[q_vec], n_results=n_results)

    print(f"\nQuery: {query!r}")
    for idx in range(len(results["ids"][0])):
        cid = results["ids"][0][idx]
        dist = results["distances"][0][idx]
        sim = round(1 - dist, 4)
        meta = results["metadatas"][0][idx]
        print(
            f"  {idx + 1}. case_id={cid} | sim={sim} | "
            f"{meta.get('court')} ({meta.get('year')}) | "
            f"{meta.get('bail_type')} | {meta.get('crime_type')} | "
            f"Outcome: {meta.get('bail_outcome')}"
        )


if __name__ == "__main__":
    col = build_vector_store()
    test_query(col, "Anticipatory bail in a dowry harassment case")
