"""Phase 7: Lightweight Starlette + Uvicorn server connecting UI/Index.html to PrecedentFinder."""

import os
import re
from pathlib import Path
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from src.guardrails import LEGAL_DISCLAIMER, check_post_retrieval, check_pre_retrieval
from src.retrieval import BailRetriever
from src.generation import generate_explanations

BASE_DIR = Path(__file__).resolve().parent.parent
UI_FILE = BASE_DIR / "UI" / "Index.html"

_retriever: BailRetriever | None = None


def get_retriever() -> BailRetriever:
    global _retriever
    if _retriever is None:
        _retriever = BailRetriever()
    return _retriever


def parse_numbered_explanations(llm_text: str, count: int) -> list[str]:
    """Extract [1], [2], [3] one-line explanations from Groq output."""
    explanations = {}
    for line in llm_text.splitlines():
        m = re.match(r"^\s*(?:\*\*)?\[(\d+)\](?:\*\*)?\s*[:\-]?\s*(.+)$", line.strip())
        if m:
            idx = int(m.group(1))
            explanations[idx] = m.group(2).strip()
    return [explanations.get(i + 1, llm_text.strip()) for i in range(count)]


async def index(request):
    return FileResponse(UI_FILE)


async def justice_bg(request):
    return FileResponse(BASE_DIR / "UI" / "justice-bg.jpg")


async def logo_png(request):
    return FileResponse(BASE_DIR / "UI" / "logo.png")


async def health(request):
    return JSONResponse({"status": "ok"})


async def api_search(request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"allowed": False, "message": "Invalid JSON request.", "cases": []}, status_code=400)

    query = str(body.get("query", "")).strip()
    allowed, reason = check_pre_retrieval(query)
    if not allowed:
        return JSONResponse(
            {
                "allowed": False,
                "message": reason,
                "query": query,
                "cases": [],
                "disclaimer": LEGAL_DISCLAIMER,
            }
        )

    retriever = get_retriever()
    hits = retriever.search(query, top_k=3)

    if not hits:
        return JSONResponse(
            {
                "allowed": True,
                "message": "No sufficiently similar Indian bail judgments were found. Try relaxing your filters (bail type, crime category, or year).",
                "query": query,
                "cases": [],
                "disclaimer": LEGAL_DISCLAIMER,
            }
        )

    llm_raw = generate_explanations(query, hits)
    verified_hits, cleaned_output = check_post_retrieval(hits, llm_raw, set(retriever.df.index))
    per_case_reasons = parse_numbered_explanations(llm_raw, len(verified_hits))

    cases = []
    for h, reason_line in zip(verified_hits, per_case_reasons):
        sections = h["ipc_sections"]
        if h["special_laws"] and h["special_laws"] != "Unknown":
            sections = f"{sections} | {h['special_laws']}"
        cases.append(
            {
                "id": h["case_id"],
                "title": h["case_title"],
                "court": f"{h['court']} · {h['year']}",
                "bailType": h["bail_type"],
                "crime": h["crime_type"],
                "prior": h["prior_cases"],
                "outcome": h["bail_outcome"],
                "sections": sections,
                "score": round(h["similarity"] * 100, 1),
                "match": reason_line,
                "source": h["source_filename"],
            }
        )

    return JSONResponse(
        {
            "allowed": True,
            "message": "OK",
            "query": query,
            "cases": cases,
            "disclaimer": LEGAL_DISCLAIMER,
        }
    )


app = Starlette(
    routes=[
        Route("/", index, methods=["GET"]),
        Route("/justice-bg.jpg", justice_bg, methods=["GET"]),
        Route("/logo.png", logo_png, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/api/search", api_search, methods=["POST"]),
    ]
)

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.app:app", host="0.0.0.0", port=port, reload=False)
