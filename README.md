# Precedent Finder — Integrated Website

This folder combines the cinematic scroll introduction with the existing Precedent Finder application.

## Experience

1. The cinematic courtroom introduction appears first.
2. Scroll through the video-led story until the **THE BOOK** moment.
3. At the end of the introduction, a full-screen white flash reveals the existing Precedent Finder interface.
4. The original search UI and `/api/search` backend remain in place.

## Run locally

Use Python 3.10 or newer.

### Windows PowerShell

```powershell
cd main
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your Groq API key to `.env`:

```env
GROQ_API_KEY=your_actual_groq_api_key
```

Then start the application from the `main` folder:

```powershell
python -m src.app
```

Open http://localhost:8000

### Linux / macOS

```bash
cd main
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your Groq API key to `.env`, then run:

```bash
python -m src.app
```

Open http://localhost:8000

## Important

- The merged frontend is `UI/Index.html`.
- The reveal video is `UI/media/precedent-reveal.mp4` and is served by the Starlette route `/media/precedent-reveal.mp4`.
- Existing search UI, API route, source assets, and ChromaDB data are retained.
- The original `.env` was intentionally not packaged because it may contain a private API key. Create your own `.env` from `.env.example`.
- Do not open `UI/Index.html` directly as a file; run the Python server so the search API and video route work.

## Agentic retrieval and comparative analysis

### Autonomous precedent retrieval (`src/agentic_retrieval.py`)

Every search on the **Find precedents** tab now runs an agent loop (up to 4 searches):

1. **Search** ChromaDB with the query and any filters parsed from it.
2. **Evaluate** the top results: average semantic similarity, how many match the crime category the query names (dowry, NDPS, 420, cyber, ...), and whether enough judgments came back. This gives a 0–100 quality score.
3. **Reformulate** when the score is too low, picking the step that targets the problem:
   - too few results → relax the most restrictive optional filter (year, then prior record, then bail type);
   - results off-topic → add a crime-category filter, or rewrite the query in the same labelled legal layout the judgments were embedded with (bail type, crime category, statutes);
   - with `GROQ_API_KEY` set → one LLM rewrite into Indian criminal-law terms (validated before use).
4. **Search again**, pool everything found, and rank judgments that meet all of the user's filters first.

A bail outcome the user asked for is never dropped. Any relaxed filter is shown in a notice and on each card ("Differs from your query on: year"). The UI's **How the search agent worked** panel shows every step, its rationale, filters and score.

### Comparative case analysis (`src/comparison.py`, `POST /api/compare`)

The **Compare granted vs rejected** tab runs the agent twice on the same facts, once locked to `Granted` and once to `Rejected`, and returns:

- the 3 closest judgments on each side (labelled G1–G3 and R1–R3) with the court's reasoning;
- **factual similarities and differences** (crime category, bail type, prior record, IPC sections, court level, parity);
- **judicial reasoning factors** detected in each judgment's reasoning (gravity, tampering risk, custodial interrogation needed / not needed, cooperation, antecedents, trial delay, Section 37 NDPS bar, ...), split into granted-only, rejected-only and both;
- the **closest contrasting pair**: the granted and rejected judgments with the most similar facts, and the factors that separate them.

With `GROQ_API_KEY` set, the LLM writes the narrative from the cited cases only, and any bullet that does not cite a valid G/R label is dropped. Without a key, a rule-based narrative is produced from the same structured data. The same guardrails as search apply (no outcome prediction, no fictional cases).

Try the two engines from the command line from `main/`:

```bash
python -m src.agentic_retrieval
python -m src.comparison
```

## AI Virtual Courtroom (`src/courtroom.py`, `POST /api/courtroom`)

A separate section of the page (**Virtual Courtroom** in the header). The user describes a case scenario, and three agents work on it:

1. **Reading the facts.** Each factor (prior record, chargesheet, custody length, parity, threats, flight, statutory bar, ...) is marked as a *confirmed fact*, *contradicted by the facts*, *conflicting* or *missing information*, always with the exact quote from the scenario. Rules do this first. With Groq, the LLM also reads the scenario, but its readings are used only when the quote it gives is found word for word in the scenario.
2. **Defence Agent.** Writes its own retrieval queries (rule-based per argument plus LLM-proposed ones), runs the agentic retriever over judgments where bail was **granted**, and for each argument picks the judgment whose recorded reasoning states that consideration. Each argument has a title, explanation, supporting judgment, citation (`case #id`, source file, court, year), the verbatim source passage, factual similarities and differences, and a verification status.
3. **Prosecution Agent.** Works independently on the same facts, retrieves judgments where bail was **rejected**, and labels each concern as a confirmed fact, missing information or a *hypothetical concern*. Hypothetical risks with no precedent support are not argued. It also rebuts each defence argument, using rejected judgments where that same point was considered and bail was still refused.
4. **Neutral Review Agent.** For every argument it checks the following: the citation exists in the dataset with a matching title, it came from retrieval, the passage is verbatim from that judgment, the passage actually states the point, the precedent's outcome and facts are comparable, the factual premise is in the scenario, and the explanation cites no statute or case that is not in the sources. From these checks it assigns **Directly supported / Partially supported / Unsupported / Insufficient evidence**. When support is thin, it runs additional retrieval itself. It lists contradictions and missing information and writes a balanced summary. Any summary containing outcome language ("bail should be granted", "likely to get bail", ...) is withheld and replaced with a rule-based one. It never decides bail.

Try it from the command line: `python -m src.courtroom`
