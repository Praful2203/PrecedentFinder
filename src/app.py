"""Phase 7: Lightweight Starlette + Uvicorn server connecting UI/Index.html to PrecedentFinder."""

import os
import re
from pathlib import Path
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.guardrails import LEGAL_DISCLAIMER, check_post_retrieval, check_pre_retrieval
from src.retrieval import BailRetriever
from src.generation import generate_explanations
from src.agentic_retrieval import AgenticRetriever
from src.comparison import CaseComparator
from src.courtroom import VirtualCourtroom

BASE_DIR = Path(__file__).resolve().parent.parent
UI_FILE = BASE_DIR / "UI" / "Index.html"

_retriever: BailRetriever | None = None
_agent: AgenticRetriever | None = None
_comparator: CaseComparator | None = None
_courtroom: VirtualCourtroom | None = None


def get_retriever() -> BailRetriever:
    global _retriever
    if _retriever is None:
        _retriever = BailRetriever()
    return _retriever


def get_agent() -> AgenticRetriever:
    global _agent
    if _agent is None:
        _agent = AgenticRetriever(get_retriever())
    return _agent


def get_comparator() -> CaseComparator:
    global _comparator
    if _comparator is None:
        _comparator = CaseComparator(get_agent())
    return _comparator


def get_courtroom() -> VirtualCourtroom:
    global _courtroom
    if _courtroom is None:
        _courtroom = VirtualCourtroom(get_agent())
    return _courtroom


def agent_payload(run: dict) -> dict:
    """The part of an agent run the UI shows under 'How the search agent worked'."""
    return {
        "iterations": run["iterations"],
        "quality": run["quality"],
        "relaxedFilters": run["relaxedFilters"],
        "requestedFilters": run["requestedFilters"],
        "categories": run["categories"],
        "llmUsed": run["llmUsed"],
        "trace": run["trace"],
    }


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
    # always revalidate the page so browsers never show a stale copy after an update
    return FileResponse(UI_FILE, headers={"Cache-Control": "no-cache"})


async def justice_bg(request):
    return FileResponse(BASE_DIR / "UI" / "justice-bg.jpg")


async def logo_png(request):
    return FileResponse(BASE_DIR / "UI" / "logo.png")


async def precedent_reveal_video(request):
    return FileResponse(BASE_DIR / "UI" / "media" / "precedent-reveal-watermark-removed.mp4", media_type="video/mp4")


async def gavel_image(request):
    return FileResponse(BASE_DIR / "UI" / "media" / "gavel.jpg", media_type="image/jpeg")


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
    run = await run_in_threadpool(get_agent().run, query, 3)
    hits = run["hits"]

    if not hits:
        return JSONResponse(
            {
                "allowed": True,
                "message": "No sufficiently similar Indian bail judgments were found, even after the search agent reformulated the query and relaxed optional filters. Try describing the facts differently.",
                "query": query,
                "cases": [],
                "agent": agent_payload(run),
                "disclaimer": LEGAL_DISCLAIMER,
            }
        )

    llm_raw = await run_in_threadpool(generate_explanations, query, hits)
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
                "unmetFilters": h.get("unmet_filters", []),
            }
        )

    message = "OK"
    if run["relaxedFilters"]:
        message = (
            f"No close matches satisfied every filter, so the search agent relaxed: {', '.join(run['relaxedFilters'])}. "
            "Check each card's metadata against your query."
        )

    return JSONResponse(
        {
            "allowed": True,
            "message": message,
            "query": query,
            "cases": cases,
            "agent": agent_payload(run),
            "disclaimer": LEGAL_DISCLAIMER,
        }
    )


async def api_compare(request):
    """Comparative case analysis: closest judgments where bail was granted vs rejected."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"allowed": False, "message": "Invalid JSON request."}, status_code=400)

    query = str(body.get("query", "")).strip()
    allowed, reason = check_pre_retrieval(query)
    if not allowed:
        return JSONResponse({"allowed": False, "message": reason, "query": query, "disclaimer": LEGAL_DISCLAIMER})

    result = await run_in_threadpool(get_comparator().compare, query)
    valid_ids = set(get_retriever().df.index)
    for side in ("granted", "rejected"):
        # Post-retrieval check: only verified dataset records; strip text fields the UI does not need.
        result[side] = [
            {k: v for k, v in c.items() if k not in ("document", "facts", "sectionList", "courtName")}
            for c in result[side]
            if c["id"] in valid_ids
        ]
    return JSONResponse({"allowed": True, "query": query, **result, "disclaimer": LEGAL_DISCLAIMER})


async def api_courtroom(request):
    """AI Virtual Courtroom: defence, prosecution and neutral review agents on one scenario."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"allowed": False, "message": "Invalid JSON request."}, status_code=400)

    scenario = str(body.get("scenario", "")).strip()[:3000]
    if len(scenario) < 40:
        return JSONResponse({"allowed": False, "message": "Please describe the case scenario in a few sentences (at least 40 characters)."})
    allowed, reason = check_pre_retrieval(scenario)
    if not allowed:
        return JSONResponse({"allowed": False, "message": reason, "disclaimer": LEGAL_DISCLAIMER})

    result = await run_in_threadpool(get_courtroom().run, scenario)
    return JSONResponse({"allowed": True, **result, "disclaimer": LEGAL_DISCLAIMER})


app = Starlette(
    routes=[
        Route("/", index, methods=["GET"]),
        Route("/justice-bg.jpg", justice_bg, methods=["GET"]),
        Route("/logo.png", logo_png, methods=["GET"]),
        Route("/media/precedent-reveal.mp4", precedent_reveal_video, methods=["GET"]),
        Route("/media/gavel.jpg", gavel_image, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/api/search", api_search, methods=["POST"]),
        Route("/api/compare", api_compare, methods=["POST"]),
        Route("/api/courtroom", api_courtroom, methods=["POST"]),
        Mount("/assets", app=StaticFiles(directory=BASE_DIR / "UI" / "assets"), name="assets"),
    ]
)

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.app:app", host="0.0.0.0", port=port, reload=False)
