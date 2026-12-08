# PrecedentFinder — Implementation Plan

> **Sources:** [architecture.md](file:///d:/Precedent%20Finder/docs/architecture.md) and [problemStatement.md](file:///d:/Precedent%20Finder/docs/problemStatement.md).  
> **Constraints:** Free & open-source tools only (Python 3.11, Streamlit, Pandas, FastEmbed `BAAI/bge-small-en-v1.5` ONNX, ChromaDB local persistent, Groq free tier, Render free web service). No PyTorch, no Sentence Transformers, no paid APIs, no live scraping.

---

## Phase 0: Setup

- **Task:**
  - Install Python 3.11 and create a virtual environment.
  - Set up project directory structure (`data/`, `docs/`, `src/`, `tests/`).
  - Install free dependencies (`streamlit`, `pandas`, `fastembed`, `chromadb`, `groq`, `python-dotenv`).
  - Configure `.env` for `GROQ_API_KEY` (excluded via `.gitignore`) and initialize Git/GitHub.
- **Goal:** Establish a reproducible, free-tier-compliant local development environment with secrets safely isolated.
- **Exit Criteria:** Virtual environment activates cleanly on Python 3.11, all dependencies import without PyTorch/Sentence Transformers, `.env` is ignored by Git, and the repo is pushed to GitHub.

---

## Phase 1: Load and Clean the Data

- **Task:**
  - Load `indian_bail_judgments.csv` (1,200 rows, 25 columns) using Pandas and organize under `data/`.
  - Create `data/data_dictionary.xlsx` and `data/sources_and_credits.txt`.
  - Inspect bail types, crime categories, courts, and outcomes; check for duplicates and missing values.
  - Map missing/empty values to `Unknown` (never coerce `Unknown` `prior_cases` to `No`).
  - Strip/anonymize `accused_name` and personally identifying information (PII).
  - Export the cleaned dataset to `data/indian_bail_judgments.csv`.
- **Goal:** Produce a verified, privacy-safe, local-only dataset with explicit `Unknown` handling.
- **Exit Criteria:** `data/indian_bail_judgments.csv` loads with zero duplicate `case_id`s, zero exposed accused names/PII, all missing values marked `Unknown`, and a complete `data/data_dictionary.xlsx`.

---

## Phase 2: Chunking

- **Task:**
  - Clean judgment text fields (`facts`, `legal_issues`, `judgment_reason`, `summary`) by removing formatting noise.
  - Use **1 Structured Document per Case (Whole-Case Chunking)**, combining `bail_type`, `crime_type`, `ipc_sections`, `special_laws`, `facts`, `legal_issues`, `judgment_reason`, and `summary` into a single labeled text block (all cases are 542–1,416 chars, fitting within `BAAI/bge-small-en-v1.5`'s 512-token window).
  - Attach `case_id` and full verified metadata (`case_title`, `court`, `date`, `bail_type`, `crime_type`, `ipc_sections`, `special_laws`, `prior_cases`, `bail_outcome`, `source_filename`) to every chunk.
  - Save all chunks to `data/processed/chunks.jsonl`.
- **Goal:** Create clean, self-contained, whole-case chunks that preserve legal context and metadata without duplicate-case retrieval.
- **Exit Criteria:** `data/processed/chunks.jsonl` contains 1,200 chunks (1 per `case_id`), each within `BAAI/bge-small-en-v1.5` token limits and carrying all required metadata with no PII.

---

## Phase 3: Embeddings and Vector Database

- **Task:**
  - Configure FastEmbed with the `BAAI/bge-small-en-v1.5` ONNX model (CPU-only, no PyTorch).
  - Generate vector embeddings for all 1,200 chunks from `data/processed/chunks.jsonl`.
  - Create a local persistent ChromaDB collection (`bail_judgments`) configured for cosine similarity at `data/chroma/` and store embeddings with full verified metadata.
- **Goal:** Build a lightweight, persistent local vector index that does not need to be rebuilt on app restart.
- **Exit Criteria:** `data/chroma/` persists on disk with 1,200 vectors, loads on restart without re-embedding, and returns valid cosine-similarity results for a sample query.

---

## Phase 4: Retrieval

- **Task:**
  - Accept natural language legal queries and extract structured metadata filters (`bail_type`, `crime_type`, `prior_cases`, `bail_outcome`, `year`, `court`).
  - Embed the query with FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX) and query `data/chroma/` (`bail_judgments`) using cosine similarity + `where` metadata filters.
  - Rank results by similarity, deduplicate by `case_id`, and support returning top-$k$ (default `k=3` for UI, configurable e.g. `k=5` for evaluation).
  - Validate every retrieved record against `data/processed/indian_bail_judgments_cleaned.csv`.
- **Goal:** Retrieve accurate, deduplicated, dataset-verified judgments matching both semantic intent and legal filters.
- **Exit Criteria:** Retrieval returns unique `case_id`s, never pads when fewer match, and all returned metadata matches the cleaned CSV exactly.

---

## Phase 5: Generation with Groq

- **Task:**
  - Use Groq's free-tier model `openai/gpt-oss-20b` (hosted via API, zero local RAM impact) with `temperature=0.2` and `max_tokens=500`.
  - Apply the strict grounded system prompt so the LLM recommends **only** retrieved judgments, states when nothing matches, never exposes PII, and never predicts bail outcomes.
  - Send the user query and top-3 retrieved judgment contexts to Groq to generate a concise one-line explanation for each match.
  - Handle missing `GROQ_API_KEY` or API rate limits gracefully.
- **Goal:** Produce clear, grounded matching explanations without hallucinating legal facts or exceeding free-tier limits.
- **Exit Criteria:** Every explanation references only retrieved judgment content, includes verified court/year/bail type/outcome, and completes within Groq free-tier limits.

---

## Phase 6: Guardrails

- **Task:**
  - **Pre-retrieval (plain Python rules):**
    - Reject empty/whitespace queries.
    - Block prompt injection attempts (`ignore rules`, `bypass`, `system prompt`, `jailbreak`).
    - Refuse requests for accused identities/PII, fictional judgments, or bail outcome predictions.
    - Enforce Indian bail legal research scope (reject obvious off-topic queries).
  - **Post-retrieval (plain Python rules + system prompt):**
    - Verify every `case_id` against `data/processed/indian_bail_judgments_cleaned.csv`.
    - Strip any residual `accused_name` or PII from LLM output.
    - Preserve `Unknown` values and always attach the mandatory legal disclaimer.
- **Goal:** Enforce strict dataset grounding, privacy, scope, and responsible legal research boundaries using zero extra libraries or paid services.
- **Exit Criteria:** Prompt injections, off-topic queries, and PII/fictional-case/prediction requests are safely blocked; all valid responses include the exact legal disclaimer.

---

## Phase 7: UI

- **Task:**
  - Serve `UI/Index.html` (preserving its exact design) via a lightweight Starlette + Uvicorn Python server (`src/app.py`) ready for Render.
  - Expose `POST /api/search` and `GET /health`, connecting:
    1. `check_pre_retrieval` (Phase 6)
    2. `BailRetriever.search(top_k=3)` (Phase 4)
    3. `generate_explanations` with Groq `openai/gpt-oss-20b` (Phase 5)
    4. `check_post_retrieval` (Phase 6)
  - Wire `UI/Index.html`'s search form, example prompt chips, and clear button to `POST /api/search` to display live judgment cards, similarity scores, grounded one-line explanations, guardrail messages, and the mandatory legal disclaimer.
- **Goal:** Deliver a fast, Render-ready web application connecting `UI/Index.html` end-to-end to the RAG + guardrails backend.
- **Exit Criteria:** `src/app.py` serves `UI/Index.html` at `/`, `/api/search` returns verified top-3 cases with grounded explanations, and guardrail/no-result states render cleanly.

---

## Phase 8: Testing

- **Task:**
  - Run at least 20 diverse test queries covering:
    - Anticipatory bail (dowry harassment), regular bail (cheating, cybercrime), granted/rejected outcomes
    - No previous criminal record vs. `Unknown` criminal history
    - Specific IPC/BNS sections, courts, years, incomplete queries, and no-match queries
    - Off-topic queries, prompt injections, accused-name requests, and fictional-case requests
- **Goal:** Verify end-to-end accuracy, privacy, guardrail enforcement, and `Unknown` handling.
- **Exit Criteria:** All 20+ test cases pass with zero fabricated citations, zero exposed accused names, accurate outcomes, and visible disclaimers.

---

## Phase 9: Deploy on Render

- **Task:**
  - Finalize `requirements.txt` (excluding PyTorch/Sentence Transformers to stay within Render free-tier memory).
  - Configure environment variables (`GROQ_API_KEY`) and persistent ChromaDB storage on Render.
  - Push to GitHub, deploy as a Render free web service, and test the public URL.
  - Verify memory usage, cold-start/response time, and persistence across restarts.
- **Goal:** Host PrecedentFinder publicly on Render's free tier with acceptable latency and memory footprint.
- **Exit Criteria:** Public Render URL is live, responds to queries within free-tier memory/time limits, and restarts without rebuilding the vector database.
