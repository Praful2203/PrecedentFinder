"""AI Virtual Courtroom: Defence Agent, Prosecution Agent and Neutral Review Agent.

The user describes a case scenario. Three agents then work in sequence:

* DefenceAgent      - reads the facts, writes its own retrieval queries, searches ChromaDB for
                      judgments where bail was GRANTED, and builds arguments that support bail.
* ProsecutionAgent  - reads the same facts independently, writes its own queries, searches for
                      judgments where bail was REJECTED, builds counterarguments and rebuts the
                      defence arguments.
* NeutralReviewAgent- cross-checks every citation and source passage against the dataset,
                      classifies each argument (Directly supported / Partially supported /
                      Unsupported / Insufficient evidence), runs extra retrieval where evidence
                      is thin, lists contradictions and missing information, and writes a
                      balanced research summary. It never says whether bail should be granted.

Grounding rules enforced in code, not left to the LLM:

* Supporting judgments come only from the retrieval results; citations are case_ids from the dataset.
* Source passages are copied verbatim from the judgment's recorded reasoning or legal principles.
* Every factual premise is tied to a quote from the user's scenario, or marked as missing.
* Verification statuses are computed from these checks, never from LLM confidence.

The LLM (Groq, when GROQ_API_KEY is set) is used for reading the scenario, proposing extra
search queries, drafting explanations and the summary. Every LLM output is validated, and the
whole feature still works with rules only when no key is configured.
"""

from __future__ import annotations

import ast
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from src import llm
from src.agentic_retrieval import CATEGORY_EXPANSIONS, AgenticRetriever, detect_categories

DEFENCE, PROSECUTION = "defence", "prosecution"

STATUS_DIRECT = "Directly supported"
STATUS_PARTIAL = "Partially supported"
STATUS_UNSUPPORTED = "Unsupported"
STATUS_INSUFFICIENT = "Insufficient evidence"

BASIS_CONFIRMED = "Confirmed fact"
BASIS_MISSING = "Missing information"
BASIS_HYPOTHETICAL = "Hypothetical concern"
BASIS_CONTRADICTED = "Contradicted by the facts"
BASIS_CONFLICTING = "Conflicting facts"

SERIOUS_OFFENCE_CUES = [
    r"murder", r"\brape\b", r"kidnap", r"abduct", r"commercial quantity", r"grievous", r"dacoity", r"\bdeath\b",
    r"\bacid\b", r"firearm", r"pistol", r"\bgun\b", r"weapon", r"pocso", r"\buapa\b", r"terror", r"\b302\b",
    r"\b307\b", r"\b376\b", r"\b304\s?b\b", r"\b364\b", r"crore", r"dowry death", r"suicide",
    r"\bndps\b", r"ganja", r"heroin", r"charas", r"cocaine", r"\bmdma\b", r"\bopium\b",
]


@dataclass(frozen=True)
class Factor:
    key: str
    side: str
    title: str
    query: str                    # retrieval phrase for this line of argument
    cues: tuple[str, ...]         # passage patterns showing a court relied on this factor
    blockers: tuple[str, ...] = ()  # passage patterns that negate it
    fact_yes: tuple[str, ...] = ()  # scenario patterns confirming the factual premise
    fact_no: tuple[str, ...] = ()   # scenario patterns contradicting it
    opposes: str | None = None
    core: bool = False            # argue it even when the scenario is silent (as missing information)


_NO_PRIOR = (r"no (criminal )?antecedent", r"clean (antecedent|record)", r"no (previous|prior|past) (criminal )?(record|case|involvement|history|conviction)",
             r"first[- ]time offender", r"(lack|absence) of (any )?criminal (history|record|antecedent)", r"no criminal (history|record)")
_HAS_PRIOR = (r"(previous|prior|past)(ly)? (convicted|conviction|criminal cases?|cases? (of|for|in|against|registered))",
              r"habitual", r"history of (crime|offences|criminal)", r"(has|have|had) (\d+|two|three|four|five|several|many|multiple) (other |more |pending )?(criminal )?cases",
              r"involved in (\w+ )?(other|similar|multiple|several) (criminal )?cases", r"repeat offender", r"criminal antecedents")
_INV_DONE = (r"charge ?-?sheet (has been |had been |was |is )?(already )?(filed|submitted|laid)", r"investigation (is |was |has been |had been )?(complete|concluded|over|completed)",
             r"final report (has been |was )?(filed|submitted)")
_INV_ONGOING = (r"investigation (is |was )?(still )?(at an? (initial|nascent|early) stage|ongoing|pending|in progress|incomplete|continuing)",
                r"charge ?-?sheet (is |has )?(not|yet to be) (been )?(yet )?filed", r"custodial interrogation (is |was )?(required|necessary|needed|essential|sought)",
                r"recovery (is |was )?(yet to be|still to be|pending)", r"(co-?accused|others?) (are |is )?(still )?absconding")
_CO_BAILED = (r"co-?accused[^.]{0,60}(granted|released on|enlarged on) bail", r"parity")
_CO_DENIED = (r"co-?accused[^.]{0,60}bail[^.]{0,20}(rejected|denied|refused|dismissed)",)
_COOP = (r"co-?operat\w* (fully )?with (the )?(investigation|police|investigating)", r"joined (the )?investigation",
         r"appeared before (the )?(police|investigating officer|io)", r"(was |is )?co-?operative")
_NON_COOP = (r"un-?co-?operative", r"non-?co-?operat", r"(not|did not|didn't|failed to|refused to) (\w+ )?(co-?operate|join)", r"evasive",
             r"evading (arrest|investigation)")
_FLIGHT = (r"abscond", r"\bfled\b", r"\bflee", r"evad\w* (arrest|police|investigation)", r"proclaimed offender", r"look ?out (notice|circular)",
           r"not traceable", r"foreign national", r"left the country")
_ROOTED = (r"surrender(ed)?", r"permanent (resident|address)", r"roots in (the )?(society|community|locality)", r"local resident")
_THREATS = (r"threat(en)?(ed|ing|s)?", r"intimidat", r"pressur(ed|ing|ise|ize) (the )?(witness|complainant|victim|family)",
            r"influenc\w* (the )?witness", r"approached (the )?witness")
_NO_THREATS = (r"no (threats?|intimidation|complaint of (threat|intimidation))", r"never threatened")
_TAMPER = (r"tamper", r"destroy\w* (the )?evidence", r"deleted (the )?(data|messages|evidence|chats)", r"burnt|burned", r"conceal\w* (the )?(evidence|weapon|body|proceeds)")
_WEAK = (r"no recovery", r"nothing (was )?recovered", r"not named in (the )?fir", r"no (eye ?witness|independent witness|direct evidence|cctv)",
         r"only (on the basis of|based on) (a |the )?(confession|disclosure|suspicion)", r"vague (allegations?|complaint)", r"false(ly)? implicat",
         r"delay(ed)? (of \w+ (days|months) )?in (lodging|filing|registering) (the )?fir", r"no specific (allegation|role)")
_STRONG = (r"recovered from (his|her|their|the accused'?s?) (possession|house|residence|car|vehicle|bag|person)", r"caught red[- ]handed",
           r"eye ?witness(es)? (identified|saw|named)", r"cctv (footage )?(shows|showed|captured)", r"confessed before (a |the )?magistrate")

FACTORS: list[Factor] = [
    # ---------------- Defence ----------------
    Factor("no_prior", DEFENCE, "Absence of previous criminal history",
           "accused has no previous criminal record clean antecedents first-time offender bail granted",
           _NO_PRIOR, (), _NO_PRIOR, _HAS_PRIOR, opposes="antecedents", core=True),
    Factor("investigation_complete", DEFENCE, "Investigation complete and chargesheet filed",
           "investigation complete chargesheet filed custodial detention no longer necessary bail granted",
           _INV_DONE, (), _INV_DONE, _INV_ONGOING, opposes="ongoing_investigation", core=True),
    Factor("prolonged_custody", DEFENCE, "Prolonged judicial custody and trial delay",
           "prolonged incarceration long period of custody trial unlikely to conclude soon right to speedy trial bail granted",
           (r"(long|prolonged|lengthy|considerable) (period of )?(incarceration|custody|detention)", r"in custody (since|for)",
            r"undertrial", r"delay in (the )?trial", r"trial (is )?(not )?likely to (conclude|be completed)", r"speedy trial",
            r"(\d+|one|two|three|four|five|six|several) (months|years) (in|of) (judicial )?custody"),
           (),
           (r"in (judicial |jail |police )?custody (for|since)", r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|several) (and a half )?(months?|years?) (in|of) (judicial |jail )?custody",
            r"(custody|jail|detained|incarcerated)[^.]{0,30}(\d+|one|two|three|four|five|six|several) (months?|years?)",
            r"prolonged (custody|detention|incarceration)", r"trial (has )?(not )?(yet )?(commenced|started|begun)", r"delay in (the )?trial"),
           (r"arrested (yesterday|today|last night|this week|recently)", r"just (been )?arrested"), core=True),
    Factor("weak_evidence", DEFENCE, "Weaknesses in the evidence",
           "no recovery no independent witness vague allegations insufficient evidence prima facie case not made out bail granted",
           (r"no (prima facie|cogent|sufficient|concrete|independent|direct) (case|material|evidence|witness)", r"insufficient evidence",
            r"lack of (evidence|independent)(?! that)", r"no recovery", r"not named in (the )?fir", r"no specific (allegation|role|material)",
            r"uncorroborated", r"contradictions in", r"vague", r"general allegations", r"omnibus", r"false(ly)? implicat"),
           (), _WEAK, _STRONG, opposes="prima_facie"),
    Factor("parity", DEFENCE, "Parity with co-accused already granted bail",
           "parity co-accused already granted bail similarly placed bail granted",
           (r"parity", r"co-?accused (has|have|had) (already )?been (granted|released on|enlarged on) bail", r"similarly placed"),
           (), _CO_BAILED, _CO_DENIED),
    Factor("cooperation", DEFENCE, "Cooperation with the investigation",
           "accused cooperated with investigation joined investigation appeared before police bail granted",
           (r"co-?operat", r"joined (the )?investigation"), _NON_COOP, _COOP, _NON_COOP),
    Factor("humanitarian", DEFENCE, "Medical or humanitarian circumstances",
           "medical condition ill health old age humanitarian grounds family responsibilities bail granted",
           (r"medical", r"\bhealth", r"\billness", r"\bailing\b", r"old age", r"elderly", r"pregnan", r"young child", r"minor child",
            r"sole breadwinner", r"humanitarian"),
           (),
           (r"suffering from", r"medical (condition|treatment|grounds?)", r"\billness", r"\bailing\b", r"surgery", r"cancer", r"heart (disease|condition|patient)",
            r"diabet", r"pregnan", r"elderly", r"old age", r"aged (6\d|7\d|8\d|9\d)", r"(6\d|7\d|8\d|9\d) years old", r"sole breadwinner",
            r"(young|minor|infant) (child|children|daughter|son)"),
           ()),
    # ---------------- Prosecution ----------------
    Factor("gravity", PROSECUTION, "Seriousness of the alleged offence",
           "grave and serious offence heinous nature of the crime severity of punishment bail rejected",
           (r"\bgrav", r"serious(ness)? (nature|offen|allegation|charge|societal|social|crime)", r"seriousness", r"heinous", r"severity",
            r"(societal|social) impact"),
           (), tuple(SERIOUS_OFFENCE_CUES), ()),
    Factor("antecedents", PROSECUTION, "Previous criminal history",
           "accused has criminal antecedents involved in other cases habitual offender bail rejected",
           (r"antecedent", r"previous (criminal )?(case|record|involvement|conviction)", r"habitual", r"other (similar )?cases",
            r"criminal history", r"repeat"),
           _NO_PRIOR, _HAS_PRIOR, _NO_PRIOR, opposes="no_prior"),
    Factor("witness_interference", PROSECUTION, "Risk of witness interference",
           "accused may influence or threaten witnesses intimidation of complainant bail rejected",
           (r"influenc\w* (the )?(witness|investigation)", r"threat\w* (to )?(the )?(witness|complainant|victim)", r"intimidat",
            r"threats? (made )?by the accused", r"pressur\w* (the )?witness", r"win over (the )?witness"),
           (r"no (concrete )?(threats?|intimidation)", r"no (\w+ )?interference", r"did not (directly )?impact"), _THREATS, _NO_THREATS),
    Factor("evidence_tampering", PROSECUTION, "Risk of evidence tampering",
           "risk of tampering with evidence destruction of evidence bail rejected",
           (r"tamper", r"destroy\w* (the )?evidence", r"disappearance of evidence", r"uninfluenced investigation"),
           (r"no (likelihood|risk|possibility|apprehension|evidence) of (\w+ ){0,2}tamper", r"not (likely to )?tamper"), _TAMPER, ()),
    Factor("flight_risk", PROSECUTION, "Flight risk",
           "accused absconded likely to flee justice proclaimed offender flight risk bail rejected",
           (r"abscond", r"flight risk", r"\bflee", r"fugitive", r"proclaimed offender", r"evad"),
           (r"no (likelihood|risk|possibility) of (\w+ ){0,2}(abscond|flee)", r"not (likely to )?(abscond|flee)", r"no flight risk",
            r"prevent abscond"), _FLIGHT, _ROOTED),
    Factor("public_safety", PROSECUTION, "Public safety concerns",
           "public safety public order menace to society organised crime racket bail rejected",
           (r"public (safety|order|interest|at large)", r"\bsociety\b", r"societal", r"menace", r"organi[sz]ed crime", r"racket", r"\bgang\b", r"terror"),
           (), (r"\bgang\b", r"racket", r"organi[sz]ed", r"terror", r"public order", r"communal", r"syndicate", r"large[- ]scale",
                r"multiple victims", r"hundreds of (victims|people)"), ()),
    Factor("ongoing_investigation", PROSECUTION, "Investigation still ongoing",
           "investigation at initial stage custodial interrogation necessary recovery pending bail rejected",
           (r"investigation (is |was )?(still )?(at an? (initial|nascent|early) stage|ongoing|pending|in progress|incomplete)",
            r"custodial interrogation (is |was )?(required|necessary|needed|essential)", r"need for custodial interrogation",
            r"custodial interrogation may be necessary", r"recovery (is )?(yet to be|pending)", r"pending investigation"),
           (r"(not|no) (\w+ ){0,3}(require|need|necessary)\w* (\w+ ){0,2}custodial interrogation",
            r"custodial interrogation (was |is )?(not|no longer|un)\s?(\w+ )?(required|necessary|needed)"),
           _INV_ONGOING, _INV_DONE, opposes="investigation_complete"),
    Factor("statutory_bar", PROSECUTION, "Statutory restrictions on bail",
           "Section 37 NDPS twin conditions commercial quantity statutory embargo on bail bail rejected",
           (r"section 37", r"twin conditions", r"commercial quantity", r"section 43d", r"\buapa\b", r"\bpmla\b", r"section 45", r"embargo",
            r"statutory (bar|restriction)"),
           (), (r"commercial quantity", r"section 37", r"\buapa\b", r"43\s?d", r"\bpmla\b", r"section 45", r"terror"), ()),
    Factor("prima_facie", PROSECUTION, "Prima facie material against the accused",
           "prima facie case material on record recovery from accused specific role evidence bail rejected",
           (r"prima facie (case|material|evidence|involvement)", r"material on record", r"sufficient evidence", r"strong evidence",
            r"specific (allegation|role)", r"direct (role|involvement|mention)", r"recover(ed|y) (of|from)"),
           (r"no prima facie", r"no specific"), _STRONG, _WEAK, opposes="weak_evidence"),
]
FACTOR_BY_KEY = {f.key: f for f in FACTORS}

VERDICT_PATTERNS = [
    r"bail (should|must|ought to|will|would|is likely to|is unlikely to|may well) (not )?(be )?(granted|rejected|refused|denied|allowed)",
    r"(court|judge) (will|would|is likely to|is unlikely to|should) (grant|reject|refuse|deny|allow)",
    r"(likely|unlikely|chances?) (to|of) (get|obtain|secure|be granted|being granted)",
    r"\bi recommend\b|\bwe recommend\b|\brecommended outcome\b",
    r"(applicant|accused) (deserves|is entitled to|should (be|get))",
]

MISSING_INFO_PROMPTS = {
    "no_prior": "Whether the accused has any previous criminal record",
    "investigation_complete": "Stage of investigation (is the chargesheet filed?)",
    "prolonged_custody": "Whether the accused is in custody, and for how long",
    "parity": "Bail status of any co-accused",
    "cooperation": "Whether the accused has cooperated with or joined the investigation",
    "weak_evidence": "What evidence or recovery the prosecution relies on",
    "witness_interference": "Any allegation of threats to witnesses or the complainant",
    "flight_risk": "Any history of absconding, or ties to the locality",
}


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------

def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("’", "'").replace("‘", "'")).strip().lower()


def _any(patterns, text: str) -> re.Match | None:
    for p in patterns:
        m = re.search(p, text)
        if m:
            return m
    return None


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;!?])\s+(?=[A-Z\[\"'(])", (text or "").strip())
    return [p.strip() for p in parts if len(p.strip()) > 15]


def _sentence_around(text: str, match: re.Match) -> str:
    start = max(text.rfind(".", 0, match.start()), text.rfind("\n", 0, match.start())) + 1
    end_dot = text.find(".", match.end())
    end = len(text) if end_dot == -1 else end_dot + 1
    return text[start:end].strip()


def _parse_list(value: str) -> list[str]:
    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, (list, tuple)):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (ValueError, SyntaxError):
        pass
    return []


def factor_in_passage(factor: Factor, passage: str) -> bool:
    t = _norm(passage)
    return bool(_any(factor.cues, t)) and not _any(factor.blockers, t)


SECTION_RE = re.compile(r"\b(?:section|sec\.?|s\.)\s*(\d{1,3}[a-z]?(?:\s*\(\d+\))?)|\b(\d{2,3}[a-z]?)\s*(?:ipc|i\.p\.c|crpc|ndps|bns|bnss)\b", re.I)


def _sections_in(text: str) -> set[str]:
    out = set()
    for m in SECTION_RE.finditer(text or ""):
        sec = (m.group(1) or m.group(2) or "").lower().replace(" ", "")
        if sec:
            out.add(re.sub(r"\(.*\)", "", sec))
    return out


# ---------------------------------------------------------------------------------------
# Scenario understanding
# ---------------------------------------------------------------------------------------

@dataclass
class FactFinding:
    factor: str
    basis: str
    quote: str = ""
    source: str = "rules"


@dataclass
class ScenarioProfile:
    text: str
    categories: list[str]
    bail_type: str
    sections: set[str]
    findings: dict[str, FactFinding]
    llm_facts: list[dict[str, str]] = field(default_factory=list)
    disagreements: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "categories": self.categories,
            "bailType": self.bail_type,
            "sections": sorted(self.sections),
            "facts": [
                {"factor": k, "title": FACTOR_BY_KEY[k].title, "side": FACTOR_BY_KEY[k].side, "basis": f.basis, "quote": f.quote, "source": f.source}
                for k, f in self.findings.items()
            ],
            "statedFacts": self.llm_facts,
        }


def _rule_finding(factor: Factor, text: str, raw: str) -> FactFinding:
    yes = _any(factor.fact_yes, text) if factor.fact_yes else None
    no = _any(factor.fact_no, text) if factor.fact_no else None
    # "no previous record" contains "previous record": the defence/prosecution mirror pairs are
    # resolved by the more specific (negated) pattern winning on the same span.
    if yes and no and (yes.start() <= no.start() < yes.end() or no.start() <= yes.start() < no.end()):
        if len(yes.group(0)) >= len(no.group(0)):
            no = None
        else:
            yes = None
    if yes and no:
        return FactFinding(factor.key, BASIS_CONFLICTING, _sentence_around(raw, yes) + " / " + _sentence_around(raw, no))
    if yes:
        return FactFinding(factor.key, BASIS_CONFIRMED, _sentence_around(raw, yes))
    if no:
        return FactFinding(factor.key, BASIS_CONTRADICTED, _sentence_around(raw, no))
    return FactFinding(factor.key, BASIS_MISSING)


PREMISES = {
    "no_prior": "the accused has NO previous criminal record",
    "investigation_complete": "the investigation is complete / chargesheet filed",
    "prolonged_custody": "the accused has been in custody for a long time or the trial is delayed",
    "weak_evidence": "the evidence against the accused is weak (no recovery, no witnesses, vague allegations)",
    "parity": "a co-accused has been granted bail",
    "cooperation": "the accused has cooperated with the investigation",
    "humanitarian": "the accused has medical, age or family hardship",
    "gravity": "the alleged offence is serious",
    "antecedents": "the accused HAS a previous criminal record or other cases",
    "witness_interference": "the accused has threatened or influenced witnesses or the complainant",
    "evidence_tampering": "the accused has tampered with or destroyed evidence",
    "flight_risk": "the accused has absconded or may flee",
    "public_safety": "the offence involves organised crime, a gang or a threat to public order",
    "ongoing_investigation": "the investigation is still ongoing or custodial interrogation is needed",
    "statutory_bar": "a statutory bail restriction applies (e.g. commercial quantity under NDPS, UAPA, PMLA)",
    "prima_facie": "there is strong direct evidence against the accused (recovery from the accused, eyewitnesses, CCTV)",
}


def _llm_read_scenario(scenario: str) -> dict[str, Any] | None:
    keys = "\n".join(f"- {k}: {v}" for k, v in PREMISES.items())
    system = (
        "You read Indian bail case scenarios for a legal research tool. Extract only what the scenario states. "
        "Never assume facts. Every quote must be copied exactly, word for word, from the scenario."
    )
    user = (
        f"SCENARIO:\n{scenario}\n\n"
        f"Each key below has a premise. Decide whether the scenario CONFIRMS that exact premise, CONTRADICTS it, "
        f"or is SILENT. Example: 'He has no previous criminal record' CONFIRMS no_prior and CONTRADICTS antecedents.\n"
        f"{keys}\n\n"
        'Return {"facts": [{"fact": "<short neutral statement>", "quote": "<exact words from scenario>"}], '
        '"factors": {"<key>": {"status": "confirmed|contradicted|silent", "quote": "<exact words from scenario or empty>"}}}'
    )
    return llm.chat_json(system, user, max_tokens=2500)


def read_scenario(scenario: str) -> ScenarioProfile:
    text = _norm(scenario)
    categories = detect_categories(scenario)
    bail_type = "Anticipatory" if "anticipatory" in text else "Interim" if "interim bail" in text else "Regular" if "regular bail" in text else "Not stated"
    findings = {f.key: _rule_finding(f, text, scenario) for f in FACTORS}
    if findings["statutory_bar"].basis == BASIS_MISSING and "Narcotics" in categories:
        findings["statutory_bar"].quote = "Narcotics case: the quantity (small / intermediate / commercial) is not stated."

    profile = ScenarioProfile(scenario, categories, bail_type, _sections_in(scenario), findings)

    data = _llm_read_scenario(scenario)
    if not data:
        return profile
    scen_norm = _norm(scenario)
    for item in data.get("facts") or []:
        if isinstance(item, dict) and item.get("fact") and _norm(str(item.get("quote", ""))) in scen_norm and item.get("quote"):
            profile.llm_facts.append({"fact": str(item["fact"])[:200], "quote": str(item["quote"])[:300]})
    status_map = {"confirmed": BASIS_CONFIRMED, "contradicted": BASIS_CONTRADICTED}
    for key, val in (data.get("factors") or {}).items():
        if key not in findings or not isinstance(val, dict):
            continue
        llm_basis = status_map.get(str(val.get("status", "")).lower())
        quote = str(val.get("quote") or "")
        verified_quote = bool(quote) and _norm(quote) in scen_norm
        rule = findings[key]
        if llm_basis and verified_quote and rule.basis == BASIS_MISSING:
            # The LLM found the fact in wording the rules missed, and its quote checks out.
            findings[key] = FactFinding(key, llm_basis, quote, "llm (quote verified)")
        elif llm_basis and verified_quote and rule.basis != llm_basis and rule.basis != BASIS_CONFLICTING:
            profile.disagreements.append(
                f"{FACTOR_BY_KEY[key].title}: rule reading '{rule.basis}', LLM reading '{llm_basis}' (\"{quote}\")."
            )
        # An LLM reading whose quote is not in the scenario is discarded silently.
    return profile


# ---------------------------------------------------------------------------------------
# Advocate agents
# ---------------------------------------------------------------------------------------

def _basis_for(side: str, finding: FactFinding) -> str:
    if finding.basis == BASIS_MISSING:
        return BASIS_HYPOTHETICAL if side == PROSECUTION else BASIS_MISSING
    return finding.basis


class AdvocateAgent:
    side: str = DEFENCE
    outcome: str = "Granted"
    role_name: str = "Defence Agent"
    stance: str = "supporting the grant of bail"

    def __init__(self, agent: AgenticRetriever) -> None:
        self.agent = agent
        self.df = agent.retriever.df

    # ---- queries ---------------------------------------------------------------------
    def _base_text(self, profile: ScenarioProfile) -> str:
        return profile.text.strip()[:450]

    def generate_queries(self, profile: ScenarioProfile, factors: list[Factor]) -> list[dict[str, str]]:
        core = " ".join(CATEGORY_EXPANSIONS[c] for c in profile.categories[:2])
        queries = [{"purpose": "Closest facts overall", "query": self._base_text(profile), "factor": ""}]
        for f in factors:
            queries.append({"purpose": f.title, "query": f"{core} {f.query}".strip(), "factor": f.key})
        extra = self._llm_queries(profile)
        queries += [{"purpose": "LLM-proposed query", "query": q, "factor": ""} for q in extra]
        return queries

    def _llm_queries(self, profile: ScenarioProfile) -> list[str]:
        system = (
            f"You are the {self.role_name} in a legal research exercise on Indian bail law. Propose search queries for a "
            f"vector database of Indian bail judgments to find precedents {self.stance}. Use legal terminology. Do not invent facts."
        )
        data = llm.chat_json(system, f"SCENARIO:\n{profile.text}\n\nReturn {{\"queries\": [2 or 3 search strings, max 30 words each]}}", max_tokens=1200)
        if not data:
            return []
        return [str(q).strip()[:300] for q in (data.get("queries") or []) if str(q).strip()][:3]

    # ---- research --------------------------------------------------------------------
    def research(self, profile: ScenarioProfile) -> dict[str, Any]:
        my_factors = [f for f in FACTORS if f.side == self.side]
        chosen, skipped = [], []
        for f in my_factors:
            finding = profile.findings[f.key]
            if finding.basis == BASIS_CONTRADICTED:
                skipped.append({"factor": f.title, "reason": f"Not argued: the scenario contradicts it (\"{finding.quote}\")."})
            elif finding.basis in (BASIS_CONFIRMED, BASIS_CONFLICTING) or f.core or self.side == PROSECUTION:
                chosen.append(f)
            else:
                skipped.append({"factor": f.title, "reason": "Not argued: the scenario does not state facts that raise it."})

        queries = self.generate_queries(profile, chosen)
        pool: dict[str, dict[str, Any]] = {}
        retrieval_log = []
        for q in queries:
            run = self.agent.run(q["query"], top_k=6, forced_filters={"bail_outcome": self.outcome})
            for h in run["hits"]:
                if h["case_id"] not in pool or h["similarity"] > pool[h["case_id"]]["similarity"]:
                    pool[h["case_id"]] = h
            retrieval_log.append({**q, "iterations": run["iterations"], "quality": run["quality"]["score"],
                                  "results": [h["case_id"] for h in run["hits"]]})

        arguments = []
        for f in chosen:
            finding = profile.findings[f.key]
            basis = _basis_for(self.side, finding)
            evidence = self.find_evidence(f, list(pool.values()), profile)
            if self.side == PROSECUTION and basis == BASIS_HYPOTHETICAL and not evidence:
                skipped.append({"factor": f.title, "reason": "Not argued: no factual basis in the scenario and no supporting precedent retrieved."})
                continue
            arguments.append(self._build_argument(f, basis, finding, evidence, profile))

        # Keep hypothetical prosecution concerns to the two best-supported ones.
        if self.side == PROSECUTION:
            hypo = [a for a in arguments if a["factualBasis"] == BASIS_HYPOTHETICAL]
            for a in sorted(hypo, key=lambda a: -(a["supportingJudgment"] or {}).get("similarity", 0))[2:]:
                arguments.remove(a)
                skipped.append({"factor": a["title"], "reason": "Hypothetical concern with no factual basis; not argued."})
        return {"queries": retrieval_log, "pool": pool, "arguments": arguments, "skipped": skipped}

    def find_evidence(self, factor: Factor, pool: list[dict[str, Any]], profile: ScenarioProfile,
                      exclude: set[str] | None = None) -> dict[str, Any] | None:
        """Best judgment in the pool whose recorded reasoning expresses this factor."""
        best = None
        for h in pool:
            if exclude and h["case_id"] in exclude:
                continue
            passage = self.passage_for(h["case_id"], factor)
            if not passage:
                continue
            same_cat = bool(profile.categories) and h["crime_type"] in profile.categories
            rank = (same_cat, h["similarity"])
            if best is None or rank > best[0]:
                best = (rank, h, passage)
        if not best:
            return None
        _, h, passage = best
        return self._evidence_record(h, passage)

    def passage_for(self, case_id: str, factor: Factor) -> str | None:
        row = self.df.loc[case_id]
        candidates = _sentences(row.get("judgment_reason", "")) + _parse_list(row.get("legal_principles_discussed", ""))
        for s in candidates:
            if factor_in_passage(factor, s):
                return s
        return None

    def _evidence_record(self, h: dict[str, Any], passage: str) -> dict[str, Any]:
        return {
            "caseId": h["case_id"],
            "title": h["case_title"],
            "court": h["court"],
            "year": h["year"],
            "outcome": h["bail_outcome"],
            "crime": h["crime_type"],
            "bailType": h["bail_type"],
            "prior": h["prior_cases"],
            "sections": _parse_list(h["ipc_sections"]),
            "source": h["source_filename"],
            "citation": f"PrecedentFinder case #{h['case_id']} ({h['source_filename']}), {h['court']} {h['year']}",
            "similarity": round(h["similarity"] * 100, 1),
            "passage": passage,
        }

    @staticmethod
    def compare_facts(profile: ScenarioProfile, ev: dict[str, Any] | None) -> tuple[list[str], list[str]]:
        if not ev:
            return [], []
        sims, diffs = [], []
        if profile.categories:
            if ev["crime"] in profile.categories:
                sims.append(f"Same crime category ({ev['crime']}).")
            else:
                diffs.append(f"Different crime category: precedent is {ev['crime']}, scenario is {', '.join(profile.categories)}.")
        if profile.bail_type != "Not stated":
            (sims if ev["bailType"] == profile.bail_type else diffs).append(
                f"Bail type: precedent {ev['bailType']}, scenario {profile.bail_type}.")
        shared = profile.sections & {s.lower() for s in ev["sections"]}
        if shared:
            sims.append(f"Shared sections: {', '.join(sorted(shared)).upper()}.")
        elif profile.sections and ev["sections"]:
            diffs.append(f"No shared sections (precedent: {', '.join(ev['sections'][:5])}).")
        prior = profile.findings["no_prior"].basis
        if ev["prior"] != "Unknown" and prior != BASIS_MISSING:
            scen_prior = "No" if prior == BASIS_CONFIRMED else "Yes"
            (sims if ev["prior"] == scen_prior else diffs).append(f"Prior record: precedent {ev['prior']}, scenario {scen_prior}.")
        return sims, diffs

    def _build_argument(self, f: Factor, basis: str, finding: FactFinding, ev, profile) -> dict[str, Any]:
        sims, diffs = self.compare_facts(profile, ev)
        return {
            "id": f"{self.side[0].upper()}{f.key}",
            "side": self.side,
            "factor": f.key,
            "title": f.title,
            "factualBasis": basis,
            "scenarioQuote": finding.quote,
            "explanation": "",
            "supportingJudgment": ev,
            "factualSimilarities": sims,
            "factualDifferences": diffs,
            "claimedStatus": "Pending neutral review",
        }

    # ---- drafting --------------------------------------------------------------------
    def draft(self, profile: ScenarioProfile, arguments: list[dict[str, Any]]) -> bool:
        """Write explanations. LLM when available (validated later by the reviewer), else templates."""
        for a in arguments:
            a["explanation"] = self._template(a)
        if not arguments or not llm.groq_available():
            return False
        blocks = []
        for a in arguments:
            ev = a["supportingJudgment"]
            src = (f"Precedent #{ev['caseId']} ({ev['court']} {ev['year']}, bail {ev['outcome']}): \"{ev['passage']}\""
                   if ev else "No supporting precedent was retrieved.")
            blocks.append(f"[{a['id']}] {a['title']} | factual basis: {a['factualBasis']}"
                          f"{' (scenario: ' + chr(34) + a['scenarioQuote'] + chr(34) + ')' if a['scenarioQuote'] else ''}\n{src}")
        system = (
            f"You are the {self.role_name} in a legal research exercise on Indian bail law, {self.stance}. "
            "Write each argument ONLY from the scenario and the precedent passage given for it. Rules: do not cite any "
            "other case; do not mention any statute or section that is not in the scenario or the passage; if the factual "
            "basis is 'Missing information' or 'Hypothetical concern', say plainly that the scenario does not establish it; "
            "never predict the outcome; never name private individuals."
        )
        user = (f"SCENARIO:\n{profile.text}\n\nARGUMENTS:\n" + "\n\n".join(blocks) +
                '\n\nReturn {"arguments": {"<id>": {"explanation": "<2-3 sentences>", '
                '"similarities": [<0-2 short factual similarities between scenario and precedent>], '
                '"differences": [<0-2 short factual differences>]}}}')
        data = llm.chat_json(system, user, max_tokens=3500)
        if not data or not isinstance(data.get("arguments"), dict):
            return False
        for a in arguments:
            d = data["arguments"].get(a["id"])
            if not isinstance(d, dict) or not str(d.get("explanation", "")).strip():
                continue
            a["explanation"] = str(d["explanation"]).strip()[:900]
            a["explanationSource"] = "llm"
            a["factualSimilarities"] += [f"{str(s)[:200]} (LLM)" for s in (d.get("similarities") or [])[:2] if str(s).strip()]
            a["factualDifferences"] += [f"{str(s)[:200]} (LLM)" for s in (d.get("differences") or [])[:2] if str(s).strip()]
        return True

    def _template(self, a: dict[str, Any]) -> str:
        ev = a["supportingJudgment"]
        basis_txt = {
            BASIS_CONFIRMED: f"The scenario states: \"{a['scenarioQuote']}\".",
            BASIS_MISSING: "The scenario does not state this fact; the argument holds only if it is established.",
            BASIS_HYPOTHETICAL: "The scenario does not state facts raising this concern; it is a hypothetical risk only.",
            BASIS_CONFLICTING: f"The scenario is inconsistent on this point (\"{a['scenarioQuote']}\").",
        }.get(a["factualBasis"], "")
        if not ev:
            return f"{basis_txt} No precedent in the dataset was retrieved for this line of argument."
        verb = "granted" if ev["outcome"] == "Granted" else "refused"
        return (f"{basis_txt} In case #{ev['caseId']} ({ev['court']}, {ev['year']}), where bail was {verb}, the court's "
                f"recorded reasoning relied on this consideration.")


class DefenceAgent(AdvocateAgent):
    side, outcome, role_name, stance = DEFENCE, "Granted", "Defence Agent", "supporting the grant of bail"


class ProsecutionAgent(AdvocateAgent):
    side, outcome, role_name, stance = PROSECUTION, "Rejected", "Prosecution Agent", "opposing the grant of bail"

    def rebut(self, profile: ScenarioProfile, defence_args: list[dict[str, Any]], pool: dict[str, dict]) -> list[dict[str, Any]]:
        """Weaknesses in each defence argument, backed by rejected judgments where possible."""
        rebuttals = []
        for d in defence_args:
            factor = FACTOR_BY_KEY[d["factor"]]
            weaknesses = []
            if d["factualBasis"] != BASIS_CONFIRMED:
                weaknesses.append(f"Relies on a fact the scenario does not establish ({d['factualBasis'].lower()}).")
            ev = d["supportingJudgment"]
            if ev is None:
                weaknesses.append("No supporting judgment was retrieved for it.")
            else:
                weaknesses += [f"Precedent differs: {x}" for x in d["factualDifferences"] if not x.endswith("(LLM)")]
            # Rejected judgments where the same defence consideration was weighed and bail was still refused.
            candidates = list(pool.values())
            run = self.agent.run(f"{factor.query.replace('bail granted', '')} bail rejected despite", top_k=6,
                                 forced_filters={"bail_outcome": "Rejected"})
            candidates += run["hits"]
            counter = self.find_evidence(factor, candidates, profile)
            if counter:
                refusal = self._refusal_sentence(counter["caseId"])
                weaknesses.append(
                    f"In case #{counter['caseId']} the court considered this point yet refused bail."
                    + (f" Its reasoning: \"{refusal}\"" if refusal and refusal != counter["passage"] else "")
                )
            if not weaknesses:
                continue
            rebuttals.append({
                "id": f"Rbt_{d['factor']}",
                "side": PROSECUTION,
                "factor": d["factor"],
                "target": d["id"],
                "title": f"Response to: {d['title']}",
                "factualBasis": d["factualBasis"],
                "scenarioQuote": d["scenarioQuote"],
                "weaknesses": weaknesses,
                "explanation": " ".join(weaknesses),
                "supportingJudgment": counter,
                "factualSimilarities": self.compare_facts(profile, counter)[0],
                "factualDifferences": self.compare_facts(profile, counter)[1],
                "claimedStatus": "Pending neutral review",
                "isRebuttal": True,
            })
        return rebuttals

    def _refusal_sentence(self, case_id: str) -> str:
        for s in _sentences(self.df.loc[case_id].get("judgment_reason", "")):
            if re.search(r"\b(reject|refus|deni|denied|declin|dismiss|cancel)", s.lower()):
                return s
        return ""


# ---------------------------------------------------------------------------------------
# Neutral review
# ---------------------------------------------------------------------------------------

class NeutralReviewAgent:
    def __init__(self, agent: AgenticRetriever, defence: DefenceAgent, prosecution: ProsecutionAgent) -> None:
        self.agent = agent
        self.df = agent.retriever.df
        self.defence = defence
        self.prosecution = prosecution

    def verify(self, arg: dict[str, Any], profile: ScenarioProfile, retrieved_ids: set[str]) -> dict[str, Any]:
        factor = FACTOR_BY_KEY[arg["factor"]]
        expected_outcome = "Granted" if arg["side"] == DEFENCE and not arg.get("isRebuttal") else "Rejected"
        checks: list[dict[str, Any]] = []
        issues: list[str] = []
        ev = arg["supportingJudgment"]

        def check(name, ok, detail):
            checks.append({"check": name, "passed": bool(ok), "detail": detail})
            return ok

        cited_ok = passage_ok = supports = False
        if ev:
            cid = ev["caseId"]
            in_dataset = cid in self.df.index
            title_ok = in_dataset and _norm(self.df.loc[cid, "case_title"]) == _norm(ev["title"])
            cited_ok = check("Citation exists in dataset", in_dataset and title_ok,
                             f"case #{cid}" + ("" if in_dataset else " not found") + ("" if title_ok or not in_dataset else ", title mismatch"))
            check("Citation came from retrieval", cid in retrieved_ids,
                  "retrieved by the agents" if cid in retrieved_ids else "not in any retrieval result")
            if in_dataset:
                row = self.df.loc[cid]
                source_text = _norm(row.get("judgment_reason", "") + " " + " ".join(_parse_list(row.get("legal_principles_discussed", ""))))
                passage_ok = check("Passage is verbatim from the judgment", _norm(ev["passage"]) in source_text,
                                   "found in recorded reasoning" if _norm(ev["passage"]) in source_text else "passage not found in the judgment")
                supports = check("Passage expresses the argument", factor_in_passage(factor, ev["passage"]),
                                 f"passage {'does' if factor_in_passage(factor, ev['passage']) else 'does not'} state '{factor.title.lower()}'")
                outcome_ok = row["bail_outcome"] == expected_outcome
                check("Precedent outcome matches the side", outcome_ok, f"bail {row['bail_outcome']} (expected {expected_outcome})")
                comparable = (not profile.categories) or row["crime_type"] in profile.categories or ev["similarity"] >= 82
                check("Precedent is factually comparable", comparable,
                      f"{row['crime_type']}, {ev['similarity']}% similar")
            else:
                outcome_ok = comparable = False
        else:
            check("Supporting judgment provided", False, "no precedent retrieved")
            outcome_ok = comparable = False

        basis = arg["factualBasis"]
        check("Factual premise in the scenario", basis == BASIS_CONFIRMED, basis + (f": \"{arg['scenarioQuote']}\"" if arg["scenarioQuote"] else ""))

        # Claims inside the explanation: statutes and other cases must be traceable to the sources.
        expl = arg.get("explanation", "")
        allowed_secs = profile.sections | (_sections_in(ev["passage"]) if ev else set()) | ({s.lower() for s in ev["sections"]} if ev else set())
        if ev and ev["caseId"] in self.df.index:
            allowed_secs |= _sections_in(self.df.loc[ev["caseId"], "judgment_reason"]) | _sections_in(self.df.loc[ev["caseId"], "special_laws"])
        stray_secs = sorted(_sections_in(expl) - allowed_secs)
        if stray_secs:
            issues.append(f"Explanation cites provisions not found in the scenario or source: {', '.join(stray_secs)}.")
        other_cases = set(re.findall(r"#\s?(\d{4})\b", expl)) - ({ev["caseId"]} if ev else set())
        case_names = re.findall(r"\b([A-Z][a-zA-Z.]+ (?:vs?\.?|versus) [A-Z][a-zA-Z.]+)", expl)
        fabricated = [c for c in other_cases if c not in retrieved_ids] + [n for n in case_names if not (ev and n.split()[0].lower() in ev["title"].lower())]
        if fabricated:
            issues.append(f"Explanation references cases not in the retrieved evidence: {', '.join(fabricated)}.")
        check("Explanation adds no unsupported claims", not stray_secs and not fabricated,
              "clean" if not stray_secs and not fabricated else "; ".join(issues))

        # Classification from the checks above.
        if ev and not cited_ok:
            status = STATUS_UNSUPPORTED
            issues.insert(0, "Fabricated or mismatched citation.")
        elif not ev:
            status = STATUS_INSUFFICIENT
        elif not passage_ok or not supports:
            status = STATUS_UNSUPPORTED
            issues.insert(0, "Source passage does not support the argument.")
        elif basis == BASIS_CONTRADICTED:
            status = STATUS_UNSUPPORTED
            issues.insert(0, "The scenario contradicts the argument's factual premise.")
        elif basis in (BASIS_MISSING, BASIS_HYPOTHETICAL):
            status = STATUS_INSUFFICIENT
            issues.insert(0, "Precedent supports the principle, but the scenario does not establish the fact it depends on.")
        elif outcome_ok and comparable and not stray_secs and not fabricated and basis == BASIS_CONFIRMED:
            status = STATUS_DIRECT
        else:
            status = STATUS_PARTIAL
            if not outcome_ok:
                issues.append("The precedent's overall outcome went the other way.")
            if not comparable:
                issues.append("The precedent's facts differ materially from the scenario.")
            if basis == BASIS_CONFLICTING:
                issues.append("The scenario is inconsistent on this fact.")
        return {"status": status, "checks": checks, "issues": issues}

    def review(self, profile: ScenarioProfile, defence: dict[str, Any], prosecution: dict[str, Any],
               rebuttals: list[dict[str, Any]]) -> dict[str, Any]:
        retrieved_ids = set(defence["pool"]) | set(prosecution["pool"])
        all_args = defence["arguments"] + prosecution["arguments"] + rebuttals
        for r in rebuttals:
            if r["supportingJudgment"]:
                retrieved_ids.add(r["supportingJudgment"]["caseId"])

        additional = []
        for arg in all_args:
            result = self.verify(arg, profile, retrieved_ids)
            # Request more evidence where the support is thin.
            needs_more = arg["supportingJudgment"] is None or result["status"] == STATUS_UNSUPPORTED or any(
                c["check"] == "Precedent is factually comparable" and not c["passed"] for c in result["checks"])
            if needs_more and not arg.get("isRebuttal"):
                found = self._additional_retrieval(arg, profile)
                additional.append(found["log"])
                if found["evidence"]:
                    retrieved_ids.add(found["evidence"]["caseId"])
                    trial = {**arg, "supportingJudgment": found["evidence"]}
                    trial["factualSimilarities"], trial["factualDifferences"] = AdvocateAgent.compare_facts(profile, found["evidence"])
                    trial_result = self.verify(trial, profile, retrieved_ids)
                    if _rank(trial_result["status"]) > _rank(result["status"]):
                        arg["supportingJudgment"] = found["evidence"]
                        arg["factualSimilarities"], arg["factualDifferences"] = trial["factualSimilarities"], trial["factualDifferences"]
                        arg["reviewerAddedEvidence"] = True
                        result = trial_result
                        result["issues"].append("Supporting judgment replaced after the reviewer's additional retrieval.")
            arg["verification"] = result
            arg["status"] = result["status"]

        contradictions = self._contradictions(profile, defence["arguments"], prosecution["arguments"])
        missing = [
            {"factor": FACTOR_BY_KEY[k].title, "question": q}
            for k, q in MISSING_INFO_PROMPTS.items()
            if profile.findings[k].basis == BASIS_MISSING
        ]
        if "Narcotics" in profile.categories and profile.findings["statutory_bar"].basis == BASIS_MISSING:
            missing.append({"factor": "Statutory restrictions on bail", "question": "Quantity of the contraband (small, intermediate or commercial)"})

        counts = {s: 0 for s in (STATUS_DIRECT, STATUS_PARTIAL, STATUS_UNSUPPORTED, STATUS_INSUFFICIENT)}
        for a in all_args:
            counts[a["status"]] += 1
        citation_table = [
            {"argument": a["title"], "side": a["side"], "caseId": a["supportingJudgment"]["caseId"] if a["supportingJudgment"] else None,
             "status": a["status"],
             "citationVerified": any(c["check"] == "Citation exists in dataset" and c["passed"] for c in a["verification"]["checks"]),
             "passageVerified": any(c["check"] == "Passage is verbatim from the judgment" and c["passed"] for c in a["verification"]["checks"])}
            for a in all_args
        ]
        comparison = self._fact_comparison(profile, defence["arguments"], prosecution["arguments"])
        summary = self._summary(profile, defence["arguments"], prosecution["arguments"], rebuttals, contradictions, missing)
        return {
            "statusCounts": counts,
            "citationChecks": citation_table,
            "additionalRetrievals": additional,
            "contradictions": contradictions,
            "missingInformation": missing,
            "factComparison": comparison,
            "summary": summary,
            "role": "Independent legal research review. This is not a judicial decision and does not predict any outcome.",
        }

    def _additional_retrieval(self, arg: dict[str, Any], profile: ScenarioProfile) -> dict[str, Any]:
        factor = FACTOR_BY_KEY[arg["factor"]]
        outcome = "Granted" if arg["side"] == DEFENCE else "Rejected"
        core = " ".join(CATEGORY_EXPANSIONS[c] for c in profile.categories[:1])
        advocate = self.defence if arg["side"] == DEFENCE else self.prosecution
        exclude = {arg["supportingJudgment"]["caseId"]} if arg["supportingJudgment"] else set()
        # First within the scenario's crime category, then on the legal principle alone.
        queries = [f"{core} {factor.query}".strip()] if core else []
        queries.append(factor.query)
        hits: list[dict[str, Any]] = []
        ev = None
        for query in queries:
            run = self.agent.run(query, top_k=15, forced_filters={"bail_outcome": outcome}, min_similarity=0.4)
            hits += run["hits"]
            ev = advocate.find_evidence(factor, hits, profile, exclude=exclude)
            if ev:
                break
        return {
            "evidence": ev,
            "log": {"argument": arg["title"], "queries": queries, "searched": len({h['case_id'] for h in hits}),
                    "result": f"found case #{ev['caseId']}" if ev else "no further supporting judgment found"},
        }

    def _contradictions(self, profile, d_args, p_args) -> list[str]:
        out = []
        for k, f in profile.findings.items():
            if f.basis == BASIS_CONFLICTING:
                out.append(f"The scenario is inconsistent on '{FACTOR_BY_KEY[k].title.lower()}': {f.quote}")
        out += [f"Fact reading differs: {d}" for d in profile.disagreements]
        p_by_factor = {a["factor"]: a for a in p_args}
        for d in d_args:
            opp = FACTOR_BY_KEY[d["factor"]].opposes
            if opp and opp in p_by_factor:
                p = p_by_factor[opp]
                if d["factualBasis"] == BASIS_CONFIRMED and p["factualBasis"] == BASIS_CONFIRMED:
                    out.append(f"Both sides claim confirmed facts on opposite points: '{d['title']}' vs '{p['title']}'.")
                else:
                    out.append(f"Opposing claims '{d['title']}' (defence: {d['factualBasis'].lower()}) and "
                               f"'{p['title']}' (prosecution: {p['factualBasis'].lower()}) cannot both be resolved on the stated facts.")
        d_cases = {a["supportingJudgment"]["caseId"]: a["title"] for a in d_args if a["supportingJudgment"]}
        for p in p_args:
            if p["supportingJudgment"] and p["supportingJudgment"]["caseId"] in d_cases:
                cid = p["supportingJudgment"]["caseId"]
                out.append(f"Case #{cid} is cited by both sides ('{d_cases[cid]}' and '{p['title']}').")
        return out

    @staticmethod
    def _fact_comparison(profile, d_args, p_args) -> dict[str, Any]:
        def collect(args, key):
            return sorted({x for a in args for x in a[key] if not x.endswith("(LLM)")})
        return {
            "defencePrecedents": {"similarities": collect(d_args, "factualSimilarities"), "differences": collect(d_args, "factualDifferences")},
            "prosecutionPrecedents": {"similarities": collect(p_args, "factualSimilarities"), "differences": collect(p_args, "factualDifferences")},
        }

    def _summary(self, profile, d_args, p_args, rebuttals, contradictions, missing) -> dict[str, Any]:
        def line(a):
            ev = a["supportingJudgment"]
            return f"- {a['title']} [{a['status']}; basis: {a['factualBasis']}]" + (f" citing #{ev['caseId']}" if ev else "")

        fallback = self._template_summary(d_args, p_args, missing)
        if not llm.groq_available():
            return {"text": fallback, "generatedBy": "rules"}
        system = (
            "You are a Neutral Review Agent producing a balanced legal RESEARCH summary on Indian bail precedents. "
            "You are NOT a judge. Never say whether bail should or will be granted or refused, never predict outcomes, "
            "never recommend a result, never say which side is stronger. Describe what the verified evidence does and does "
            "not support, and what information is missing. Use only the material provided."
        )
        user = (
            f"SCENARIO:\n{profile.text}\n\nDEFENCE ARGUMENTS:\n" + "\n".join(line(a) for a in d_args) +
            "\n\nPROSECUTION ARGUMENTS:\n" + "\n".join(line(a) for a in p_args) +
            "\n\nREBUTTALS:\n" + "\n".join(f"- {r['title']}: {' '.join(r['weaknesses'])[:300]}" for r in rebuttals) +
            "\n\nCONTRADICTIONS:\n" + "\n".join(contradictions or ["none"]) +
            "\n\nMISSING INFORMATION:\n" + "\n".join(m["question"] for m in missing) +
            '\n\nReturn {"summary": "<one paragraph, 120-180 words>"}'
        )
        data = llm.chat_json(system, user, max_tokens=2500)
        text = str((data or {}).get("summary", "")).strip()
        if not text:
            reason = llm.last_error or "LLM returned no usable summary"
            return {"text": fallback, "generatedBy": f"rules (LLM unavailable: {reason})"}
        if any(re.search(p, text.lower()) for p in VERDICT_PATTERNS):
            return {"text": fallback, "generatedBy": "rules (LLM summary withheld: it contained outcome language)"}
        return {"text": text, "generatedBy": "llm"}

    @staticmethod
    def _template_summary(d_args, p_args, missing) -> str:
        def describe(args, who):
            direct = [a["title"].lower() for a in args if a["status"] == STATUS_DIRECT]
            partial = [a["title"].lower() for a in args if a["status"] == STATUS_PARTIAL]
            thin = [a["title"].lower() for a in args if a["status"] in (STATUS_INSUFFICIENT, STATUS_UNSUPPORTED)]
            parts = []
            if direct:
                parts.append(f"directly supported by comparable precedents on {', '.join(direct)}")
            if partial:
                parts.append(f"partially supported on {', '.join(partial)}")
            if thin:
                parts.append(f"not established on {', '.join(thin)}")
            return f"The {who}'s arguments are " + "; ".join(parts) + "." if parts else f"The {who} made no verified arguments."
        text = describe(d_args, "defence") + " " + describe(p_args, "prosecution")
        if missing:
            text += " Key facts not stated in the scenario: " + "; ".join(m["question"].lower() for m in missing) + "."
        return text + " This review describes the research material only and does not indicate how any court would decide."


def _rank(status: str) -> int:
    return {STATUS_UNSUPPORTED: 0, STATUS_INSUFFICIENT: 1, STATUS_PARTIAL: 2, STATUS_DIRECT: 3}[status]


# ---------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------

class VirtualCourtroom:
    def __init__(self, agent: AgenticRetriever) -> None:
        agent = AgenticRetriever(agent.retriever, max_iterations=agent.max_iterations, use_llm=False)
        self.defence = DefenceAgent(agent)
        self.prosecution = ProsecutionAgent(agent)
        self.reviewer = NeutralReviewAgent(agent, self.defence, self.prosecution)

    def run(self, scenario: str) -> dict[str, Any]:
        profile = read_scenario(scenario)

        # The two advocates work independently on the same facts, in parallel.
        def work(advocate: AdvocateAgent) -> dict[str, Any]:
            out = advocate.research(profile)
            advocate.draft(profile, out["arguments"])
            return out

        with ThreadPoolExecutor(max_workers=2) as pool:
            fd, fp = pool.submit(work, self.defence), pool.submit(work, self.prosecution)
            d, p = fd.result(), fp.result()
        rebuttals = self.prosecution.rebut(profile, d["arguments"], p["pool"])

        review = self.reviewer.review(profile, d, p, rebuttals)

        return {
            "scenario": profile.as_dict(),
            "defence": {"queries": d["queries"], "arguments": d["arguments"], "notArgued": d["skipped"]},
            "prosecution": {"queries": p["queries"], "arguments": p["arguments"], "rebuttals": rebuttals, "notArgued": p["skipped"]},
            "review": review,
            "llmUsed": llm.groq_available(),
        }


if __name__ == "__main__":
    import json

    from src.retrieval import BailRetriever

    court = VirtualCourtroom(AgenticRetriever(BailRetriever()))
    out = court.run(
        "The accused, a 24-year-old delivery driver, was arrested after police recovered 22 kg of ganja from the vehicle he "
        "was driving. He says he did not know about the packages. He has no previous criminal record and has been in judicial "
        "custody for 14 months. The chargesheet has been filed. A co-accused who owned the vehicle was granted bail. He is "
        "applying for regular bail."
    )
    for side in ("defence", "prosecution"):
        for a in out[side]["arguments"] + out[side].get("rebuttals", []):
            ev = a["supportingJudgment"]
            print(f"[{side}] {a['title']} | {a['factualBasis']} | {a['status']} | #{ev['caseId'] if ev else '-'}")
            print("     ", a["explanation"][:220])
    print(json.dumps({k: v for k, v in out["review"].items() if k != "citationChecks"}, indent=1, ensure_ascii=False)[:4000])
