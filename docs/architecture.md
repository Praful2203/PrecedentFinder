# PrecedentFinder — System Architecture

> **Source:** Derived from [problemStatement.md](file:///d:/Precedent%20Finder/docs/problemStatement.md).

PrecedentFinder is split into two distinct pipelines:
1. **Offline Ingestion Pipeline** — validates, anonymizes, chunks, embeds, and persists the local Indian bail judgment dataset into ChromaDB.
2. **Online Retrieval & Generation Pipeline** — handles user queries in Streamlit, enforces pre/post-retrieval guardrails, performs semantic + metadata search against ChromaDB, and generates grounded one-line explanations via Groq.

---

## 1. High-Level System Overview

```mermaid
flowchart LR
    subgraph Offline["Offline Ingestion Pipeline"]
        A["Local CSV Dataset<br/>indian_bail_judgments.csv"] --> B["Validation &<br/>PII Anonymization"]
        B --> C["Text Cleaning &<br/>Chunking"]
        C --> D["FastEmbed<br/>BAAI/bge-small-en-v1.5"]
        D --> E[("ChromaDB<br/>Persistent Vector Store")]
    end

    subgraph Online["Online Retrieval Pipeline"]
        F["User Query<br/>Streamlit UI"] --> G["Pre-Retrieval<br/>Guardrails"]
        G --> H["Query & Filter<br/>Extraction"]
        H --> I["FastEmbed<br/>Query Embedding"]
        I --> E
        E --> J["Top-3 Deduplicated<br/>Judgments"]
        J --> K["Groq Free Tier<br/>Grounded Explanation"]
        K --> L["Post-Retrieval<br/>Guardrails & Disclaimer"]
        L --> F
    end
```

---

## 2. Offline Ingestion Pipeline

The offline pipeline runs **once** (or whenever the local dataset is updated) to build the persistent vector index without requiring PyTorch or Sentence Transformers.

```mermaid
flowchart TD
    A["Raw Dataset<br/>data/indian_bail_judgments.csv<br/>1,200 rows, 25 columns"] --> B["Pandas Loader &<br/>Schema Validation"]
    B --> C["Missing Value Handling<br/>Empty -> Unknown"]
    C --> D["PII & Name Removal<br/>Strip accused_name & identifiers"]
    D --> E["Split Fields<br/>Searchable Text vs. Metadata"]
    E --> F["Chunking<br/>Retain case_id & metadata per chunk"]
    F --> G["FastEmbed ONNX<br/>BAAI/bge-small-en-v1.5"]
    G --> H[("ChromaDB<br/>Local Persistent Storage<br/>Cosine Similarity")]
```

### Key Offline Components
- **Loader & Validator (`pandas`):** Reads `indian_bail_judgments.csv`, checks required columns, deduplicates records, and maps missing/empty values to `Unknown` (never coercing `Unknown` prior criminal history to `No`).
- **Privacy & Anonymization:** Strips `accused_name` and any personally identifying details from searchable text and stored metadata.
- **Chunking:** Combines `facts`, `legal_issues`, `judgment_reason`, and `summary` into clean text chunks while attaching verified metadata (`case_id`, `case_title`, `court`, `date`, `bail_type`, `crime_type`, `ipc_sections`, `special_laws`, `prior_cases`, `bail_outcome`, `source_filename`).
- **Embedding & Storage:** Uses `FastEmbed` (`BAAI/bge-small-en-v1.5` ONNX) to generate embeddings and persists them in a local `ChromaDB` collection configured for cosine similarity.

---

## 3. Online Retrieval & Generation Pipeline

The online pipeline serves real-time natural language queries through Streamlit on Render's free web service, strictly bounded by the local dataset and guardrails.

```mermaid
flowchart TD
    A["User Natural Language Query<br/>Streamlit UI"] --> B{"Pre-Retrieval Guardrails<br/>Scope, Prompt Injection,<br/>PII / Fictional Case Check"}
    B -- "Blocked" --> C["Safe Refusal Message<br/>Explain Scope & Rules"]
    B -- "Allowed" --> D["Groq LLM<br/>Extract Legal Filters & Intent"]
    D --> E["FastEmbed ONNX<br/>Embed User Query"]
    E --> F[("ChromaDB<br/>Cosine Similarity +<br/>Metadata Filters")]
    F --> G["Deduplicate by case_id<br/>& Rank Top 3"]
    G --> H{"Matches Found?"}
    H -- "No" --> I["No Results Screen<br/>Suggest Relaxing Filters"]
    H -- "Yes (1 to 3)" --> J["Dataset Verification<br/>Validate Citations & Outcomes"]
    J --> K["Groq LLM<br/>Generate 1-Line Grounded<br/>Match Explanation"]
    K --> L["Post-Retrieval Guardrails<br/>Strip PII, Check Unknowns,<br/>Attach Legal Disclaimer"]
    L --> M["Render Judgment Cards<br/>& Footer in Streamlit"]
```

### Key Online Components
- **Pre-Retrieval Guardrails:** Rejects off-topic queries, blocks prompt injection attempts, and refuses requests for fictional judgments or accused identities.
- **Query & Filter Extraction:** Parses natural language into semantic query text + structured metadata filters (`bail_type`, `crime_type`, `ipc_sections`, `prior_cases`, `court`, `year`, `bail_outcome`).
- **Retrieval & Deduplication:** Queries persistent `ChromaDB` using cosine similarity and metadata filters, deduplicates chunks by `case_id`, and selects up to 3 relevant judgments (never padding if fewer match).
- **Grounded Generation (`Groq` Free Tier):** Generates a concise one-line explanation of why each judgment matches, strictly using retrieved judgment content.
- **Post-Retrieval Guardrails & UI:** Verifies every field against the local dataset, ensures `Unknown` values are preserved, strips any residual PII, and always renders the required legal disclaimer and footer.

---

## 4. Tech Stack Summary (Free & Open-Source Only)

| Component | Choice | Purpose |
| :--- | :--- | :--- |
| **Runtime** | Python 3.11 | Core application language |
| **Frontend** | Streamlit | Legal research UI & judgment cards |
| **Data** | Pandas | CSV loading, cleaning, validation |
| **Embeddings** | FastEmbed (`BAAI/bge-small-en-v1.5`) | Lightweight ONNX embeddings (no PyTorch) |
| **Vector DB** | ChromaDB | Local persistent cosine-similarity store |
| **LLM** | Groq (Free Tier) | Filter extraction & grounded explanations |
| **Hosting** | Render (Free Tier) | Public web deployment |
