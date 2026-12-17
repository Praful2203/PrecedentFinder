"""Comparative case analysis: bail granted vs bail rejected.

For a fact pattern, the agentic retriever finds the closest judgments where bail was
GRANTED and, separately, where it was REJECTED. The two groups are then compared on:

* facts and metadata (crime category, bail type, prior record, statutes, court, parity),
* judicial reasoning factors detected in each judgment's reasoning text,
* the closest granted/rejected pair (most similar facts, different outcomes).

The structured comparison is computed deterministically from the dataset. When a
GROQ_API_KEY is configured, the LLM writes a grounded narrative on top of it; every
bullet must cite the case labels it relies on ([G1], [R2], ...) or it is dropped.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from typing import Any

import numpy as np

from src import llm
from src.agentic_retrieval import AgenticRetriever

OUTCOMES = ("Granted", "Rejected")

# Reasoning factors judges rely on in bail orders, detected in each judgment's reasoning.
# Each entry: (factor, cue patterns, opposite factor, patterns that flip it to the opposite).
# The flip patterns are checked first so "did not require custodial interrogation" is not
# read as "custodial interrogation needed".
FACTOR_RULES: list[tuple[str, list[str], str | None, list[str]]] = [
    ("Gravity of the offence",
     [r"\bgrav", r"serious(ness)? (nature|offen|allegation|charge|societal|social)", r"seriousness", r"heinous", r"severity"], None, []),
    ("Specific allegations / direct role",
     [r"specific (allegation|role|accusation)", r"direct (role|involvement|mention)", r"active role"],
     "No specific role / vague or general allegations",
     [r"(absence|lack) of specific", r"no specific", r"no (assigned |definite )?role", r"vague", r"general allegations",
      r"omnibus", r"over-?implicat", r"false(ly)? implicat"]),
    ("Prima facie material against the accused",
     [r"prima facie (case|material|evidence|involvement)", r"material on record", r"sufficient evidence", r"strong evidence"],
     "Weak or insufficient evidence",
     [r"no (prima facie|cogent|sufficient|concrete) (case|material|evidence)", r"insufficient evidence", r"lack of evidence(?! that)",
      r"no evidence"]),
    ("Risk of tampering with evidence or witnesses",
     [r"tamper", r"influenc\w* (the )?(witness|investigation)", r"threat\w* (to )?(the )?witness", r"threats? (made )?by the accused",
      r"intimidat", r"interfere"],
     "No risk of tampering shown",
     [r"no (likelihood|risk|possibility|apprehension|evidence) of (\w+ ){0,2}tamper", r"not (likely to )?tamper",
      r"no (concrete )?threats", r"no (\w+ )?interference"]),
    ("Flight risk / absconding",
     [r"abscond", r"flight risk", r"\bflee", r"fugitive", r"proclaimed offender", r"evad"],
     "No flight risk",
     [r"no (likelihood|risk|possibility) of (\w+ ){0,2}(abscond|flee)", r"not (likely to )?(abscond|flee)", r"no flight risk"]),
    ("Criminal antecedents",
     [r"antecedent", r"previous (criminal )?(case|record|involvement|conviction)", r"habitual", r"repeat",
      r"other (similar )?cases", r"criminal history"],
     "Clean antecedents",
     [r"no (criminal )?antecedent", r"clean (antecedent|record)", r"no (previous|prior) (criminal )?(record|case|involvement)",
      r"first[- ]time offender"]),
    ("Custodial interrogation needed",
     [r"custodial interrogation"],
     "Custodial interrogation not needed",
     [r"(not|no) (\w+ ){0,3}(require|need|necessary|warrant)\w* (\w+ ){0,2}custodial interrogation",
      r"custodial interrogation (was |is )?(not|no longer|un)\s?(\w+ )?(required|necessary|needed|warranted)",
      r"(lack|absence) of (necessity|need) for custodial",
      r"no need for custodial"]),
    ("Cooperation with investigation",
     [r"cooperat", r"co-operat", r"joined (the )?investigation"],
     "Non-cooperation with investigation",
     [r"un-?co-?operative", r"non-?co-?operat", r"(not|failed to|did not|refused to) (\w+ )?co-?operat", r"evasive"]),
    ("Investigation complete / chargesheet filed",
     [r"charge ?-?sheet", r"investigation (is |was |has been |had been )?(complete|concluded|over)"], None, []),
    ("Long custody / trial delay",
     [r"(long|prolonged|lengthy|considerable) (period of )?(incarceration|custody|detention|time)", r"\bdelay",
      r"trial (is )?(not )?likely", r"undertrial", r"in custody (since|for)", r"speedy trial"], None, []),
    ("Parity with co-accused", [r"parity", r"co-accused"], None, []),
    ("Statutory bar / stricter bail conditions",
     [r"section 37", r"twin conditions", r"commercial quantity", r"section 43d", r"\buapa\b", r"\bpmla\b", r"section 45",
      r"embargo"], None, []),
    ("Default bail (Section 167(2) CrPC)", [r"167\s*\(2\)", r"default bail"], None, []),
    ("Humanitarian grounds (health, age, family)",
     [r"medical", r"\bhealth", r"\billness", r"\bailing\b", r"old age", r"elderly", r"pregnan", r"young child", r"minor child",
      r"young age"], None, []),
    ("Matrimonial or civil nature of the dispute",
     [r"civil (nature|dispute)", r"matrimonial (dispute|discord)", r"reunite", r"reconcil", r"long-standing marriage"], None, []),
    ("Settlement / compromise", [r"compromise", r"settle"], None, []),
    ("Misuse of liberty / breach of bail conditions",
     [r"misuse", r"violat\w* (of )?(the )?(bail )?condition", r"abuse of (liberty|bail|the process)"], None, []),
    ("Personal liberty (Article 21)", [r"article 21", r"personal liberty", r"bail is the rule"], None, []),
    ("Procedural lapse / illegal arrest",
     [r"illegal(ly)? (arrest|detention|detained)", r"arnesh kumar", r"section 41",
      r"without (assigning|recording) reasons", r"non-application of mind"], None, []),
    ("Recovery of weapon, contraband or property", [r"recover"], None, []),
]

REASONING_FACTORS: list[str] = []
for _name, _pats, _opp, _flip in FACTOR_RULES:
    REASONING_FACTORS.append(_name)
    if _opp:
        REASONING_FACTORS.append(_opp)

DISCLAIMER_NOTE = (
    "Comparisons describe how past courts reasoned on their own facts. They do not predict how any "
    "court will decide a new application."
)


def detect_factors(text: str) -> list[str]:
    t = text.lower()
    found = []
    for name, pats, opposite, flips in FACTOR_RULES:
        if opposite and any(re.search(p, t) for p in flips):
            found.append(opposite)
        elif any(re.search(p, t) for p in pats):
            found.append(name)
    return found


def _parse_list(value: str) -> list[str]:
    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, (list, tuple)):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (ValueError, SyntaxError):
        pass
    return [] if value in ("", "Unknown", "[]") else [value]


def _court_level(court: str) -> str:
    c = court.lower()
    if "supreme" in c:
        return "Supreme Court"
    if "high court" in c:
        return "High Court"
    if "session" in c or "district" in c or "special" in c:
        return "Trial / Sessions court"
    return "Other"


def _tally(values: list[str]) -> str:
    counts = Counter(values)
    return ", ".join(f"{v} ×{n}" if n > 1 else v for v, n in counts.most_common())


class CaseComparator:
    def __init__(self, agent: AgenticRetriever) -> None:
        self.agent = agent
        self.retriever = agent.retriever
        self.df = agent.retriever.df

    # ---- retrieval ----------------------------------------------------------------

    @staticmethod
    def neutral_query(query: str) -> str:
        """Remove outcome/comparison wording so both outcome searches start from the same facts."""
        q = re.sub(
            r"\b(compare|comparison|comparative|contrast|versus|vs\.?|granted|rejected|denied|refused|"
            r"allowed|dismissed|and|or)\b",
            " ",
            query,
            flags=re.IGNORECASE,
        )
        q = re.sub(r"\bwhere bail was\b|\bbail was\b", " bail ", q, flags=re.IGNORECASE)
        q = re.sub(r"\s+", " ", q).strip(" ,.;")
        return q or query

    def compare(self, query: str, per_side: int = 3) -> dict[str, Any]:
        base = self.neutral_query(query)
        runs = {o: self.agent.run(base, top_k=per_side, forced_filters={"bail_outcome": o}) for o in OUTCOMES}

        cases: list[dict[str, Any]] = []
        for outcome in OUTCOMES:
            prefix = outcome[0]  # G / R
            for i, h in enumerate(runs[outcome]["hits"], 1):
                cases.append(self._case_record(f"{prefix}{i}", h))

        granted = [c for c in cases if c["outcome"] == "Granted"]
        rejected = [c for c in cases if c["outcome"] == "Rejected"]

        result: dict[str, Any] = {
            "searchQuery": base,
            "granted": granted,
            "rejected": rejected,
            "agent": {o.lower(): self._agent_summary(runs[o]) for o in OUTCOMES},
            "note": DISCLAIMER_NOTE,
        }
        if not granted or not rejected:
            missing = "granted" if not granted else "rejected"
            result["message"] = (
                f"No sufficiently similar judgments where bail was {missing} were found, so a comparison "
                "is not possible. Try describing the facts more broadly."
            )
            result["factual"] = []
            result["reasoning"] = {"both": [], "grantedOnly": [], "rejectedOnly": []}
            result["closestPair"] = None
            result["analysis"] = None
            return result

        result["factual"] = self._factual_comparison(granted, rejected)
        result["reasoning"] = self._reasoning_comparison(granted, rejected)
        result["closestPair"] = self._closest_pair(granted, rejected)
        result["analysis"] = self._narrative(query, granted, rejected, result)
        result["message"] = "OK"
        return result

    def _case_record(self, label: str, hit: dict[str, Any]) -> dict[str, Any]:
        row = self.df.loc[hit["case_id"]]
        reasoning = row.get("judgment_reason", "")
        facts = row.get("facts", "")
        sections = hit["ipc_sections"]
        if hit["special_laws"] and hit["special_laws"] != "Unknown":
            sections = f"{sections} | {hit['special_laws']}"
        return {
            "label": label,
            "id": hit["case_id"],
            "title": hit["case_title"],
            "court": f"{hit['court']} · {hit['year']}",
            "courtName": hit["court"],
            "year": hit["year"],
            "bailType": hit["bail_type"],
            "crime": hit["crime_type"],
            "prior": hit["prior_cases"],
            "outcome": hit["bail_outcome"],
            "sections": sections,
            "sectionList": _parse_list(hit["ipc_sections"]),
            "parity": row.get("parity_argument_used", "Unknown"),
            "landmark": row.get("landmark_case", "Unknown"),
            "score": round(hit["similarity"] * 100, 1),
            "factors": detect_factors(f"{reasoning} {row.get('summary', '')}"),
            "reasoning": reasoning,
            "facts": facts,
            "document": hit["document"],
            "source": hit["source_filename"],
            "unmetFilters": hit.get("unmet_filters", []),
        }

    @staticmethod
    def _agent_summary(run: dict[str, Any]) -> dict[str, Any]:
        return {
            "iterations": run["iterations"],
            "quality": run["quality"],
            "relaxedFilters": run["relaxedFilters"],
            "trace": run["trace"],
        }

    # ---- structured comparison ----------------------------------------------------

    def _factual_comparison(self, granted, rejected) -> list[dict[str, Any]]:
        def row(attr, getter, multi=False):
            gv = [v for c in granted for v in (getter(c) if multi else [getter(c)])]
            rv = [v for c in rejected for v in (getter(c) if multi else [getter(c)])]
            shared = sorted((set(gv) & set(rv)) - {"Unknown", ""})
            known = [v for v in gv + rv if v not in ("Unknown", "")]
            relation = "similar" if shared else ("different" if known else "unknown")
            return {
                "attribute": attr,
                "granted": _tally(gv) or "None recorded",
                "rejected": _tally(rv) or "None recorded",
                "shared": shared,
                "relation": relation,
            }

        return [
            row("Crime category", lambda c: c["crime"]),
            row("Bail type", lambda c: c["bailType"]),
            row("Prior criminal record", lambda c: c["prior"]),
            row("IPC sections", lambda c: c["sectionList"], multi=True),
            row("Court level", lambda c: _court_level(c["courtName"])),
            row("Parity argument raised", lambda c: "Yes" if c["parity"] == "True" else "No"),
            row("Landmark judgment", lambda c: "Yes" if c["landmark"] == "True" else "No"),
        ]

    def _reasoning_comparison(self, granted, rejected) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {"both": [], "grantedOnly": [], "rejectedOnly": []}
        for factor in REASONING_FACTORS:
            g = [c["label"] for c in granted if factor in c["factors"]]
            r = [c["label"] for c in rejected if factor in c["factors"]]
            if not g and not r:
                continue
            item = {"factor": factor, "granted": g, "rejected": r}
            if g and r:
                out["both"].append(item)
            elif g:
                out["grantedOnly"].append(item)
            else:
                out["rejectedOnly"].append(item)
        for k in out:
            out[k].sort(key=lambda it: -(len(it["granted"]) + len(it["rejected"])))
        return out

    def _closest_pair(self, granted, rejected) -> dict[str, Any]:
        """Most factually similar granted/rejected pair: same kind of facts, opposite outcome."""
        texts = [f"{c['facts']}" for c in granted + rejected]
        vecs = np.array([v for v in self.retriever.embedder.embed(texts)])
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        g_vecs, r_vecs = vecs[: len(granted)], vecs[len(granted):]
        sims = g_vecs @ r_vecs.T
        gi, ri = np.unravel_index(int(np.argmax(sims)), sims.shape)
        g, r = granted[gi], rejected[ri]
        same_attrs = [
            name for name, key in (("crime category", "crime"), ("bail type", "bailType"), ("prior record", "prior"))
            if g[key] == r[key] and g[key] != "Unknown"
        ]
        return {
            "granted": g["label"],
            "rejected": r["label"],
            "factSimilarity": round(float(sims[gi, ri]) * 100, 1),
            "sharedAttributes": same_attrs,
            "sharedSections": sorted(set(g["sectionList"]) & set(r["sectionList"])),
            "sharedFactors": [f for f in g["factors"] if f in r["factors"]],
            "grantedOnlyFactors": [f for f in g["factors"] if f not in r["factors"]],
            "rejectedOnlyFactors": [f for f in r["factors"] if f not in g["factors"]],
        }

    # ---- narrative ----------------------------------------------------------------

    def _narrative(self, query, granted, rejected, structured) -> dict[str, Any]:
        llm_out = self._llm_narrative(query, granted, rejected, structured)
        if llm_out:
            return {**llm_out, "generatedBy": "llm"}
        return {**self._rule_narrative(granted, rejected, structured), "generatedBy": "rules"}

    def _llm_narrative(self, query, granted, rejected, structured) -> dict[str, Any] | None:
        if not llm.groq_available():
            return None
        labels = {c["label"] for c in granted + rejected}
        blocks = []
        for c in granted + rejected:
            blocks.append(
                f"[{c['label']}] Outcome: {c['outcome']} | {c['court']} | Bail: {c['bailType']} | Crime: {c['crime']} | "
                f"Prior record: {c['prior']} | Sections: {c['sections']}\n"
                f"Facts: {c['facts']}\nReasoning: {c['reasoning']}"
            )
        pair = structured["closestPair"]
        system = (
            "You are PrecedentFinder, an Indian bail judgment research assistant. Compare judgments where bail was "
            "GRANTED with judgments where bail was REJECTED. STRICT RULES: use ONLY the judgments provided; every "
            "bullet must cite the case labels it relies on in square brackets, e.g. [G1] or [R2]; never invent facts, "
            "cases or citations; never name the accused or any private individual; never predict outcomes or give "
            "legal advice; treat 'Unknown' as unknown. Draw on ALL the judgments, not just one pair: similarities and "
            "differences should be patterns across the granted group versus the rejected group. Describe only what these "
            "judgments show (e.g. 'In these judgments...'); do not generalise about how courts will act."
        )
        user = (
            f"Research query: {query}\n\nJUDGMENTS\n" + "\n\n".join(blocks) +
            f"\n\nClosest contrasting pair by facts: [{pair['granted']}] vs [{pair['rejected']}].\n\n"
            'Return {"factual_similarities": [3-5 bullets], "key_differences": [3-5 bullets on facts that differ], '
            '"granted_reasoning": [2-4 bullets: why courts granted bail], '
            '"rejected_reasoning": [2-4 bullets: why courts refused bail], '
            '"pair_analysis": "2-3 sentences on what separates the closest pair", '
            '"takeaway": "1-2 sentences on the distinguishing considerations, phrased as research observations"}'
        )
        data = llm.chat_json(system, user, max_tokens=2500)
        if not data:
            return None

        def clean_list(items) -> list[str]:
            out = []
            for item in items if isinstance(items, list) else []:
                text = str(item).strip()
                cited = set(re.findall(r"\[([GR]\d)\]", text))
                if text and cited and cited <= labels:
                    out.append(text)
            return out[:5]

        def clean_text(text) -> str:
            text = str(text or "").strip()
            cited = set(re.findall(r"\[([GR]\d)\]", text))
            return text if cited <= labels else ""

        result = {
            "factualSimilarities": clean_list(data.get("factual_similarities")),
            "keyDifferences": clean_list(data.get("key_differences")),
            "grantedReasoning": clean_list(data.get("granted_reasoning")),
            "rejectedReasoning": clean_list(data.get("rejected_reasoning")),
            "pairAnalysis": clean_text(data.get("pair_analysis")),
            "takeaway": clean_text(data.get("takeaway")),
        }
        if not (result["factualSimilarities"] or result["keyDifferences"]):
            return None
        return result

    @staticmethod
    def _rule_narrative(granted, rejected, structured) -> dict[str, Any]:
        refs = lambda labels: " ".join(f"[{l}]" for l in labels)  # noqa: E731
        sims, diffs = [], []
        for row in structured["factual"]:
            if row["relation"] == "similar":
                sims.append(f"{row['attribute']}: both groups include {', '.join(row['shared'][:4])}.")
            elif row["relation"] == "different" and row["attribute"] != "Landmark judgment":
                diffs.append(f"{row['attribute']}: granted cases show {row['granted']}; rejected cases show {row['rejected']}.")
        g_secs = {sec: [c["label"] for c in granted if sec in c["sectionList"]] for c0 in granted for sec in c0["sectionList"]}
        r_secs = {sec: [c["label"] for c in rejected if sec in c["sectionList"]] for c0 in rejected for sec in c0["sectionList"]}
        only_r = [f"{sec} {refs(r_secs[sec])}" for sec in r_secs if sec not in g_secs]
        only_g = [f"{sec} {refs(g_secs[sec])}" for sec in g_secs if sec not in r_secs]
        if only_r:
            diffs.append(f"Sections invoked only in rejected cases: {', '.join(only_r[:5])}.")
        if only_g:
            diffs.append(f"Sections invoked only in granted cases: {', '.join(only_g[:5])}.")
        for item in structured["reasoning"]["both"][:2]:
            sims.append(f"Both groups discuss {item['factor'].lower()} {refs(item['granted'] + item['rejected'])}.")

        granted_reasons = [
            f"{it['factor']} {refs(it['granted'])}" for it in structured["reasoning"]["grantedOnly"][:4]
        ] or [f"{c['label']}: {c['reasoning']}" for c in granted[:2]]
        rejected_reasons = [
            f"{it['factor']} {refs(it['rejected'])}" for it in structured["reasoning"]["rejectedOnly"][:4]
        ] or [f"{c['label']}: {c['reasoning']}" for c in rejected[:2]]

        pair = structured["closestPair"]
        pair_text = (
            f"[{pair['granted']}] and [{pair['rejected']}] have the most similar facts ({pair['factSimilarity']}% similar)"
            + (f" and share {', '.join(pair['sharedAttributes'])}" if pair["sharedAttributes"] else "")
            + ". "
            + (f"The granted order turns on {', '.join(f.lower() for f in pair['grantedOnlyFactors'][:3])}. "
               if pair["grantedOnlyFactors"] else "")
            + (f"The rejected order turns on {', '.join(f.lower() for f in pair['rejectedOnlyFactors'][:3])}."
               if pair["rejectedOnlyFactors"] else "")
        ).strip()

        g_top = structured["reasoning"]["grantedOnly"][:2]
        r_top = structured["reasoning"]["rejectedOnly"][:2]
        takeaway = ""
        if g_top or r_top:
            takeaway = (
                "In these judgments, "
                + (f"orders granting bail emphasised {' and '.join(i['factor'].lower() for i in g_top)}" if g_top else "")
                + ("; " if g_top and r_top else "")
                + (f"orders refusing bail emphasised {' and '.join(i['factor'].lower() for i in r_top)}" if r_top else "")
                + "."
            )
        return {
            "factualSimilarities": sims[:5],
            "keyDifferences": diffs[:5],
            "grantedReasoning": granted_reasons,
            "rejectedReasoning": rejected_reasons,
            "pairAnalysis": pair_text,
            "takeaway": takeaway,
        }


if __name__ == "__main__":
    import json

    from src.retrieval import BailRetriever

    comp = CaseComparator(AgenticRetriever(BailRetriever()))
    res = comp.compare("Anticipatory bail in a dowry harassment case against in-laws")
    slim = {k: v for k, v in res.items() if k not in ("granted", "rejected", "agent")}
    for side in ("granted", "rejected"):
        for c in res[side]:
            print(c["label"], c["id"], c["crime"], c["bailType"], c["prior"], c["score"], c["factors"])
    print(json.dumps(slim, indent=2, ensure_ascii=False))
