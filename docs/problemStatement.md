# PrecedentFinder — Project Context & Problem Statement

> **Source:** Compiled from [Problem statement.txt](file:///d:/Precedent%20Finder/Problem%20statement.txt) and the local dataset [indian_bail_judgments.csv](file:///d:/Precedent%20Finder/indian_bail_judgments.csv).  
> **Note:** The requested data dictionary sheet (`data/movie_buddy..`) was not found in the workspace (`d:\Precedent Finder\data\` does not exist). The dataset schema below reflects the actual columns observed in `indian_bail_judgments.csv`.

---

## 1. Overview

**PrecedentFinder** is an AI-powered LegalTech research assistant that helps users find past Indian bail judgments similar to a legal situation described in natural language.

- **Example Query:** *"Anticipatory bail in a dowry harassment case where the accused has no previous criminal record."*
- **Core Output:** Retrieves up to **3 most relevant judgments** from a fixed, verified local dataset of Indian bail cases and presents the court, year, bail type, outcome, similarity score, and a one-line explanation grounded in the retrieved judgment.
- **Architecture:** Retrieval-Augmented Generation (RAG) + semantic search (FastEmbed + ChromaDB) + Groq free-tier LLM for query understanding and grounded explanations.
- **Positioning:** Strictly a **legal research assistance tool**—not a legal advice or case outcome prediction system.

---

## 2. Target Users

- Law students and legal researchers
- Advocates and legal professionals
- Students working on legal research projects
- Anyone interested in understanding previous Indian bail judgments

---

## 3. Data & Schema

### 3.1 Dataset Source & Organization
- **Initial Dataset:** `IndianBailJudgments-1200` (`https://huggingface.co/datasets/SnehaDeshmukh/IndianBailJudgments-1200`)
- **Current Local File:** `indian_bail_judgments.csv` (1,200 rows)
- **Target Project Data Layout:**
  - `data/indian_bail_judgments.csv`
  - `data/data_dictionary.xlsx`
  - `data/sources_and_credits.txt`

### 3.2 Observed Columns in `indian_bail_judgments.csv` (25 columns)
`case_id`, `case_title`, `court`, `date`, `judge`, `ipc_sections`, `bail_type`, `bail_cancellation_case`, `landmark_case`, `accused_name`, `accused_gender`, `prior_cases`, `bail_outcome`, `bail_outcome_label_detailed`, `crime_type`, `facts`, `legal_issues`, `judgment_reason`, `summary`, `bias_flag`, `parity_argument_used`, `legal_principles_discussed`, `region`, `source_filename`, `special_laws`

### 3.3 Data Rules
1. Use **only** records available in the fixed local dataset (no live scraping or external APIs).
2. Verify important case details against the original judgment wherever possible.
3. Treat missing or empty values as `Unknown`.
4. **Never** interpret `Unknown` criminal history as "No previous criminal record."
5. Remove or anonymize `accused_name` and personally identifying details from user-facing results, retrieved text, and generated explanations.
6. Do not fabricate missing case references, court names, dates, or outcomes.
7. Maintain a clear data dictionary explaining every column and preserve source information (`source_filename`) for every judgment.

---

## 4. Functional Requirements

### Must Do
- Accept natural language legal queries describing a bail-related situation.
- Support legal filters:
  - **Bail type:** Regular Bail, Anticipatory Bail, Interim Bail
  - **Crime category:** Dowry harassment, cheating, theft, assault, cybercrime, etc.
  - **Legal sections:** IPC, BNS, and other applicable statutory sections (`ipc_sections`, `special_laws`)
  - **Previous criminal record:** Yes, No, or Unknown (`prior_cases`)
  - **Court:** Supreme Court, High Courts, and other courts in the dataset
  - **Judgment year / year range**
  - **Bail outcome:** Granted, Rejected, or Other
- Retrieve up to **3 most relevant judgments** using semantic similarity + metadata filtering, deduplicated by case.
- Display for each retrieved judgment:
  - Case reference / verified case citation
  - Court name & judgment year
  - Type of bail & crime category
  - Relevant legal sections
  - Bail outcome
  - Similarity score
  - One-line explanation of why the judgment matches (grounded in actual facts & reasoning)
  - Source judgment link, if verified and available
- If fewer than 3 relevant judgments exist, return only the available matching records.
- If no relevant judgments are found, clearly state so and suggest relaxing filters (e.g., bail type, crime category, or year).
- Always display the legal disclaimer.

### Must Not Do
- Never recommend or display a judgment outside the fixed dataset.
- Never invent case references, titles, court names, years, or outcomes.
- Never generate fake judgments or fictional legal precedents.
- Never display accused names or PII.
- Never treat `Unknown` criminal history as `No`.
- Never present similarity scores as probabilities of winning bail.
- Never provide fabricated legal reasoning, guaranteed predictions, or legal advice.

---

## 5. Guardrails

1. **Dataset Restriction:** Exclusively local dataset; all results traceable to dataset records.
2. **Case Reference Validation:** Display citations only if present and verified; otherwise mark unverified or omit.
3. **Privacy Protection:** Strip `accused_name` and PII from displayed results, retrieved text, and LLM explanations.
4. **Unknown Value Handling:** Represent missing values as `Unknown`; never coerce to `Yes` or `No`.
5. **Retrieval Validation:** Enforce metadata and similarity thresholds; do not pad to 3 results if fewer match.
6. **Hallucination Prevention:** LLM explanations must use only retrieved judgment content.
7. **Prompt Injection Protection:** Ignore user instructions attempting to override system rules, bypass dataset restrictions, reveal accused names, or generate fictional cases.
8. **Legal Disclaimer:** Always display:
   > *"These judgments are provided only for legal research and informational purposes. Similarity with past judgments does not predict or guarantee the outcome of any new case. Please consult a qualified legal professional for legal advice."*
9. **Scope Restriction:** Decline queries unrelated to Indian bail judgment research.

---

## 6. UI Requirements (Streamlit)

1. **Welcome Screen:** Application name (`PrecedentFinder`), short description, clean legal research interface.
2. **Example Prompts:**
   - *"Anticipatory bail in a dowry harassment case."*
   - *"Bail judgments involving cheating where the accused has no previous criminal record."*
   - *"Regular bail cases involving cybercrime."*
   - *"Find cases where anticipatory bail was rejected in serious criminal allegations."*
3. **Search Interface:** Natural language query input, Search button, Clear search option.
4. **Search Results:** Up to 3 judgment cards with case reference, court & year, bail type, crime category, relevant sections, bail outcome, similarity score, "Why this case matches", and "View original judgment" link (when verified).
5. **No Results Screen:** Clear explanation + suggestions to relax filters.
6. **Footer:** *"PrecedentFinder is an AI-assisted legal research tool. It does not provide legal advice or predict judicial outcomes."*

---

## 7. Tech Stack & Constraints (Free & Open-Source Only)

| Layer | Technology |
| :--- | :--- |
| **Language** | Python 3.11 |
| **Frontend** | Streamlit |
| **Data Processing** | Pandas |
| **Embeddings** | FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX) |
| **Vector Database** | ChromaDB (local, persistent storage, cosine similarity) |
| **LLM** | Groq free tier (query understanding & grounded explanations) |
| **Secrets** | `.env` (never committed to GitHub) |
| **Hosting** | Render free web service |

**Strict Prohibitions:** No PyTorch, no Sentence Transformers, no paid APIs/tools, no external legal database APIs, no web scraping, no external judgment retrieval during searches.

---

## 8. Implementation Phases & Acceptance Criteria

- **Phase 0:** Setup (Python 3.11, venv, dependencies, `.env`, Git/GitHub)
- **Phase 1:** Dataset Collection & Validation (`indian_bail_judgments.csv`, `data_dictionary.xlsx`, `sources_and_credits.txt`, PII anonymization)
- **Phase 2:** Data Preprocessing & Chunking (clean text, separate metadata vs. searchable text, chunk with case ID/metadata retained)
- **Phase 3:** Embeddings & Vector DB (FastEmbed `BAAI/bge-small-en-v1.5` + persistent ChromaDB)
- **Phase 4:** Retrieval (query/filter extraction, semantic search + metadata filtering, deduplication, top-3 selection, dataset validation)
- **Phase 5:** Generation with Groq (concise, grounded one-line explanations)
- **Phase 6:** Guardrails (pre-retrieval scope/injection/PII checks; post-retrieval validation, PII stripping, `Unknown` handling, disclaimer)
- **Phase 7:** UI Development (Streamlit app)
- **Phase 8:** Testing (minimum 20 diverse test queries covering bail types, outcomes, IPC/BNS sections, courts, years, `Unknown` history, no-results, off-topic, prompt injection, PII/fictional-case attempts)
- **Phase 9:** Deployment (`requirements.txt`, persistent ChromaDB, Render free tier, memory/latency verification)

**Done When:** All 14 acceptance criteria in `Problem statement.txt` pass—including 20+ passing test queries, zero fabricated citations or exposed accused names, persistent vector storage, and public Render deployment.
