"""Autonomous precedent retrieval.

An agent loop around BailRetriever:

    search -> evaluate retrieval quality -> (if insufficient) pick a reformulation -> search again

Quality is scored deterministically (semantic similarity, crime-category alignment and
result coverage), so every decision is explainable and works without an LLM. When a
GROQ_API_KEY is configured the agent can also ask the LLM for one legal-terminology
rewrite of the query; its output is validated before use.

Results from every iteration are pooled, deduplicated by case_id and re-ranked, and
the full trace of what the agent did is returned for display in the UI.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src import llm
from src.retrieval import BailRetriever, extract_filters

# Crime categories exactly as they appear in the dataset's crime_type column.
CRIME_CATEGORIES = [
    "Narcotics",
    "Theft or Robbery",
    "Dowry Harassment",
    "Sexual Offense",
    "Fraud or Cheating",
    "Cyber Crime",
    "Extortion",
    "Kidnapping",
    "Murder",
    "Attempt to Murder",
    "Domestic Violence",
]

# Lay and statutory cues for each category (regexes, matched on lower-cased query).
CATEGORY_CUES: dict[str, list[str]] = {
    "Narcotics": [r"\bndps\b", r"narcotic", r"\bdrugs?\b", r"ganja", r"heroin", r"cocaine", r"charas",
                  r"opium", r"psychotropic", r"contraband", r"\bsmack\b", r"\bmdma\b", r"cannabis", r"poppy"],
    "Theft or Robbery": [r"theft", r"robbery", r"dacoity", r"snatch", r"burglary", r"stolen", r"\bstole\b",
                         r"\b379\b", r"\b380\b", r"\b392\b", r"\b395\b", r"\b411\b"],
    "Dowry Harassment": [r"dowry", r"\b498\s?a\b", r"\b304\s?b\b", r"in-?laws"],
    "Sexual Offense": [r"\brape\b", r"sexual", r"molest", r"pocso", r"\b376\b", r"\b354\b", r"modesty"],
    "Fraud or Cheating": [r"cheat", r"fraud", r"\b420\b", r"forg", r"\b467\b", r"\b468\b", r"\b471\b",
                          r"embezzl", r"misappropriat", r"\bscam\b", r"\b406\b", r"\b409\b", r"criminal breach of trust"],
    "Cyber Crime": [r"cyber", r"\bonline\b", r"\bit act\b", r"\b66\s?[cd]\b", r"hack", r"phishing",
                    r"internet", r"social media", r"\botp\b"],
    "Extortion": [r"extort", r"\b384\b", r"\b386\b", r"\b387\b", r"protection money"],
    "Kidnapping": [r"kidnap", r"abduct", r"\b363\b", r"\b364\b", r"\b365\b", r"\b366\b", r"ransom"],
    "Murder": [r"(?<!attempt to )murder", r"\b302\b", r"homicide", r"\bkilled\b", r"\bkilling\b"],
    "Attempt to Murder": [r"attempt to murder", r"attempted murder", r"\b307\b"],
    "Domestic Violence": [r"domestic violence", r"\bdv act\b", r"wife beating", r"matrimonial cruelty"],
}

# Legal vocabulary appended when reformulating a query that names a category.
CATEGORY_EXPANSIONS: dict[str, str] = {
    "Narcotics": "NDPS Act narcotic drugs psychotropic substances recovery of contraband quantity Section 37",
    "Theft or Robbery": "theft robbery dacoity IPC 379 392 395 recovery of stolen property",
    "Dowry Harassment": "dowry harassment cruelty by husband and in-laws IPC 498A 304B Dowry Prohibition Act",
    "Sexual Offense": "sexual offence rape POCSO IPC 376 354 statement of prosecutrix",
    "Fraud or Cheating": "cheating fraud forgery criminal breach of trust IPC 420 406 467 468 471",
    "Cyber Crime": "cyber crime Information Technology Act 66C 66D online fraud electronic evidence",
    "Extortion": "extortion threats demand for money IPC 384 386",
    "Kidnapping": "kidnapping abduction IPC 363 364 365 366 ransom",
    "Murder": "murder IPC 302 homicide eyewitness post-mortem",
    "Attempt to Murder": "attempt to murder IPC 307 grievous injuries",
    "Domestic Violence": "domestic violence cruelty matrimonial dispute Protection of Women from Domestic Violence Act",
}

# Order in which the agent relaxes optional filters when too few results come back.
RELAX_ORDER = ["year", "prior_cases", "bail_type", "crime_type"]

FILTER_LABELS = {
    "year": "year",
    "prior_cases": "prior criminal record",
    "bail_type": "bail type",
    "crime_type": "crime category",
    "bail_outcome": "bail outcome",
}

# Similarity band of this embedding model on this dataset: on-topic queries land
# around 0.83-0.88, loosely related ones around 0.70-0.74.
SIM_FLOOR = 0.70
SIM_CEIL = 0.85
SUFFICIENT_SCORE = 0.62
MIN_CATEGORY_MATCH = 2 / 3


def detect_categories(query: str) -> list[str]:
    q = query.lower()
    found = [cat for cat, cues in CATEGORY_CUES.items() if any(re.search(c, q) for c in cues)]
    if "Attempt to Murder" in found and "Murder" in found and not re.search(r"(?<!attempt to )\bmurder\b|\b302\b", q):
        found.remove("Murder")
    return found


@dataclass
class QualityReport:
    score: float
    sufficient: bool
    mean_similarity: float
    category_match: float | None
    coverage: float
    issues: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score * 100, 1),
            "sufficient": self.sufficient,
            "meanSimilarity": round(self.mean_similarity * 100, 1),
            "categoryMatch": None if self.category_match is None else round(self.category_match * 100, 1),
            "coverage": round(self.coverage * 100, 1),
            "issues": self.issues,
        }


def evaluate(hits: list[dict[str, Any]], categories: list[str], top_k: int) -> QualityReport:
    """Score the top_k hits for relevance to the query intent."""
    top = hits[:top_k]
    coverage = min(1.0, len(top) / top_k) if top_k else 0.0
    mean_sim = sum(h["similarity"] for h in top) / len(top) if top else 0.0
    sim_score = max(0.0, min(1.0, (mean_sim - SIM_FLOOR) / (SIM_CEIL - SIM_FLOOR)))

    issues: list[str] = []
    if not top:
        issues.append("no judgments matched the search and filters")
    elif coverage < 1:
        issues.append(f"only {len(top)} of {top_k} judgments found")
    if top and sim_score < 0.5:
        issues.append(f"low semantic similarity (average {mean_sim * 100:.1f}%)")

    if categories:
        cat_match = sum(1 for h in top if h["crime_type"] in categories) / top_k if top_k else 0.0
        if top and cat_match < MIN_CATEGORY_MATCH:
            issues.append(f"results do not focus on the requested crime category ({', '.join(categories)})")
        score = 0.4 * sim_score + 0.4 * cat_match + 0.2 * coverage
    else:
        cat_match = None
        score = 0.7 * sim_score + 0.3 * coverage

    sufficient = (
        score >= SUFFICIENT_SCORE
        and coverage >= 1.0
        and (cat_match is None or cat_match >= MIN_CATEGORY_MATCH)
    )
    return QualityReport(score, sufficient, mean_sim, cat_match, coverage, issues)


def structured_query(query: str, categories: list[str], filters: dict[str, Any]) -> str:
    """Rewrite the query in the same labelled layout the judgments were embedded with."""
    parts = []
    if isinstance(filters.get("bail_type"), str):
        parts.append(f"Bail Type: {filters['bail_type']}")
    if categories:
        parts.append(f"Crime Category: {' / '.join(categories)}")
    if filters.get("prior_cases") == "No":
        parts.append("Prior Criminal Record: No")
    parts.append(f"Facts: {query}")
    if categories:
        parts.append("Legal Issues: " + "; ".join(CATEGORY_EXPANSIONS[c] for c in categories))
    return "\n".join(parts)


def _llm_rewrite(query: str, report: QualityReport, filters: dict[str, Any], locked: set[str]) -> dict[str, Any] | None:
    """Ask Groq for one search rewrite. Output is validated; anything unexpected is discarded."""
    system = (
        "You improve search queries for a vector database of Indian bail judgments. "
        "Rewrite the user's query in precise Indian criminal-law terminology (statutes, IPC/BNS sections, "
        "bail concepts) so that semantically similar judgments are found. Never invent facts, case names or outcomes. "
        f"Allowed crime categories: {', '.join(CRIME_CATEGORIES)}."
    )
    relaxable = [k for k in filters if k not in locked]
    user = (
        f"Original query: {query}\n"
        f"Current metadata filters: {filters or 'none'}\n"
        f"Problems with the last search: {'; '.join(report.issues) or 'weak relevance'}\n"
        f"Filters you may drop: {relaxable or 'none'}\n\n"
        'Return {"query": "<rewritten search text, max 60 words>", '
        '"crime_category": "<one allowed category or null>", "drop_filters": [<filter names to drop>]}'
    )
    data = llm.chat_json(system, user, max_tokens=600)
    if not data:
        return None
    new_q = str(data.get("query") or "").strip()
    if not new_q or len(new_q) > 600:
        return None
    cat = data.get("crime_category")
    cat = cat if cat in CRIME_CATEGORIES else None
    drops = [d for d in (data.get("drop_filters") or []) if isinstance(d, str) and d in relaxable]
    return {"query": new_q, "crime_category": cat, "drop_filters": drops}


def _describe_filters(filters: dict[str, Any]) -> dict[str, str]:
    out = {}
    for k, v in filters.items():
        out[FILTER_LABELS.get(k, k)] = " / ".join(v) if isinstance(v, list) else str(v)
    return out


class AgenticRetriever:
    """Search, evaluate, reformulate and re-search until results are good enough."""

    def __init__(self, retriever: BailRetriever, max_iterations: int = 4, use_llm: bool = True) -> None:
        self.retriever = retriever
        self.max_iterations = max_iterations
        self.use_llm = use_llm

    def run(
        self,
        query: str,
        top_k: int = 3,
        forced_filters: dict[str, Any] | None = None,
        min_similarity: float = 0.45,
    ) -> dict[str, Any]:
        forced_filters = forced_filters or {}
        filters = extract_filters(query)
        # Forced filters (e.g. bail_outcome for comparisons) override anything parsed from the text.
        for k in list(filters):
            if k in forced_filters:
                filters.pop(k)
        filters.update(forced_filters)
        locked = set(forced_filters) | {"bail_outcome"}  # never silently drop an outcome the user asked for
        requested = dict(filters)
        categories = detect_categories(query)

        pool: dict[str, dict[str, Any]] = {}
        trace: list[dict[str, Any]] = []
        tried: set[str] = set()
        search_text = query
        action, rationale = "Initial search", "Search the vector database with the query as written."
        relaxed: list[str] = []
        report: QualityReport | None = None

        for step in range(1, self.max_iterations + 1):
            fetch_k = max(top_k * 4, 10)
            hits = self.retriever.search_with_filters(search_text, filters, top_k=fetch_k, min_similarity=min_similarity)
            for h in hits:
                prev = pool.get(h["case_id"])
                if prev is None or h["similarity"] > prev["similarity"]:
                    pool[h["case_id"]] = h
            ranked_step = self._rank(hits, categories)
            report = evaluate(ranked_step, categories, top_k)
            trace.append(
                {
                    "step": step,
                    "action": action,
                    "rationale": rationale,
                    "query": search_text,
                    "filters": _describe_filters(filters),
                    "found": len(hits),
                    "quality": report.as_dict(),
                    "verdict": "sufficient" if report.sufficient else "insufficient",
                }
            )
            if report.sufficient or step == self.max_iterations:
                break

            nxt = self._next_action(query, categories, filters, report, tried, locked)
            if nxt is None:
                trace[-1]["verdict"] += " (no further reformulation available)"
                break
            name, action, rationale, search_text, filters, dropped = nxt
            tried.add(name)
            relaxed.extend(d for d in dropped if d not in relaxed)

        final_hits = self._select(list(pool.values()), categories, top_k, requested)
        final_report = evaluate(final_hits, categories, top_k)
        return {
            "hits": final_hits,
            "trace": trace,
            "iterations": len(trace),
            "quality": final_report.as_dict(),
            "categories": categories,
            "requestedFilters": _describe_filters(requested),
            "relaxedFilters": [FILTER_LABELS.get(r, r) for r in relaxed if r in requested],
            "llmUsed": any(t["action"].startswith("LLM") for t in trace),
        }

    # ---- planning -----------------------------------------------------------------

    def _next_action(self, query, categories, filters, report, tried, locked):
        """Choose the reformulation that targets the most pressing issue."""
        too_few = report.coverage < 1.0
        off_category = report.category_match is not None and report.category_match < MIN_CATEGORY_MATCH

        candidates: list[str] = []
        if too_few:
            # Not enough judgments pass the filters: rewording cannot help, so relax first.
            candidates += ["relax"]
        elif off_category:
            candidates += ["category_filter", "legal_expansion"]
        candidates += ["llm_rewrite", "legal_expansion", "category_filter" if off_category else "", "relax"]
        candidates = [c for c in candidates if c]

        for name in candidates:
            if name in tried and name != "relax":
                continue
            planned = self._plan(name, query, categories, filters, report, locked)
            if planned is not None:
                return (name, *planned)
        return None

    def _plan(self, name, query, categories, filters, report, locked):
        new_filters = dict(filters)
        if name == "category_filter":
            if not categories or "crime_type" in filters:
                return None
            new_filters["crime_type"] = categories[0] if len(categories) == 1 else list(categories)
            return (
                "Add crime-category filter",
                f"Results drifted away from {', '.join(categories)}; restrict the search to that crime category.",
                structured_query(query, categories, new_filters),
                new_filters,
                [],
            )
        if name == "legal_expansion":
            if not categories and not any(k in filters for k in ("bail_type", "prior_cases")):
                return None
            return (
                "Reformulate with legal terminology",
                "Rewrite the query in the structured legal layout the judgments are indexed with "
                "(bail type, crime category, statutes) to sharpen the semantic match.",
                structured_query(query, categories, filters),
                new_filters,
                [],
            )
        if name == "llm_rewrite":
            if not (self.use_llm and llm.groq_available()):
                return None
            out = _llm_rewrite(query, report, filters, locked)
            if out is None:
                return None
            if out["crime_category"] and "crime_type" not in new_filters and out["crime_category"] in categories:
                new_filters["crime_type"] = out["crime_category"]
            for d in out["drop_filters"]:
                new_filters.pop(d, None)
            return (
                "LLM query rewrite",
                "Ask the language model to restate the query in precise Indian criminal-law terms.",
                out["query"],
                new_filters,
                out["drop_filters"],
            )
        if name == "relax":
            for key in RELAX_ORDER:
                if key in new_filters and key not in locked:
                    new_filters.pop(key)
                    label = FILTER_LABELS.get(key, key)
                    reason = "; ".join(report.issues) or "too few results"
                    return (
                        f"Relax {label} filter",
                        f"{reason[0].upper() + reason[1:]}; drop the most restrictive optional filter ({label}) and search again.",
                        structured_query(query, categories, new_filters) if categories else query,
                        new_filters,
                        [key],
                    )
            return None
        return None

    # ---- ranking ------------------------------------------------------------------

    @staticmethod
    def _rank(hits: list[dict[str, Any]], categories: list[str]) -> list[dict[str, Any]]:
        def key(h):
            bonus = 0.05 if categories and h["crime_type"] in categories else 0.0
            return h["similarity"] + bonus

        return sorted(hits, key=key, reverse=True)

    def _select(
        self, pool: list[dict[str, Any]], categories: list[str], top_k: int, requested: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Prefer judgments that satisfy every filter the user asked for, then rank by relevance."""
        ranked = self._rank(pool, categories)
        annotated = []
        for h in ranked:
            unmet = [FILTER_LABELS.get(k, k) for k, v in requested.items() if not _matches(h, k, v)]
            annotated.append({**h, "unmet_filters": unmet})
        # Stable sort: crime category first, then explicit filters, relevance order within ties.
        annotated.sort(key=lambda h: (bool(categories) and h["crime_type"] not in categories, len(h["unmet_filters"])))
        return annotated[:top_k]


def _matches(hit: dict[str, Any], key: str, value: Any) -> bool:
    actual = str(hit.get(key, ""))
    if isinstance(value, (list, tuple, set)):
        return actual in value
    return actual == str(value)


if __name__ == "__main__":
    import json

    agent = AgenticRetriever(BailRetriever())
    for q in [
        "Anticipatory bail in a dowry harassment case where the accused has no previous criminal record",
        "my client was caught with ganja in his car and arrested, can bail be given",
        "Bail judgments involving cheating or fraud where bail was rejected in 2015",
    ]:
        out = agent.run(q)
        print(f"\n=== {q}")
        for t in out["trace"]:
            print(f"  step {t['step']}: {t['action']} | filters={t['filters']} | found={t['found']} | "
                  f"score={t['quality']['score']} | {t['verdict']} | issues={t['quality']['issues']}")
        for h in out["hits"]:
            print(f"   -> {h['case_id']} {h['similarity']} {h['crime_type']} {h['bail_type']} {h['bail_outcome']} {h['year']}")
        print("  relaxed:", out["relaxedFilters"], "final:", json.dumps(out["quality"]))
