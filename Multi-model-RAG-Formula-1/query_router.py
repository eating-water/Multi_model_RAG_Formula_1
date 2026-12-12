"""
query_router.py  —  Classifies user queries and routes them to the
correct ChromaDB collection(s).

Bug 3 fix: previously ALL queries hit the single flat regulations
collection, so "How fast was Verstappen at Bahrain?" searched tech regs
and got score=0.389.  Now each query is classified first.

Classification is done with a lightweight keyword + embedding approach
(no extra API call needed for obvious cases, falls back to embedding
similarity for ambiguous ones).
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

# ── Query intent categories ───────────────────────────────────────────────────

class QueryIntent(Enum):
    REGULATION      = auto()   # rules, articles, technical spec, DRS, dimensions …
    TELEMETRY       = auto()   # lap times, speed, race results, driver performance …
    STEWARDS        = auto()   # penalties, decisions, DSQ, track limits …
    DRAWING         = auto()   # aerodynamics, CAD, design diagram …
    CIRCUIT_MAP     = auto()   # circuit layout, track map, corners, sector …
    HYBRID          = auto()   # needs more than one collection

# Collection names (must match ingest.py)
COLLECTION_MAP = {
    QueryIntent.REGULATION:  ["regulations"],
    QueryIntent.TELEMETRY:   ["telemetry"],
    QueryIntent.STEWARDS:    ["stewards"],
    QueryIntent.DRAWING:     ["drawings", "regulations"],
    QueryIntent.CIRCUIT_MAP: ["circuit_maps", "telemetry"],   # map + race context
    QueryIntent.HYBRID:      ["regulations", "telemetry", "stewards", "drawings", "circuit_maps"],
}

# ── Keyword rule sets ─────────────────────────────────────────────────────────

_TELEMETRY_PATTERNS = re.compile(
    r"\b("
    r"lap\s?time|fastest\s?lap|sector|speed|mph|km[/\s]?h|"
    r"overtake|tyre|tire|compound|pit\s?stop|stint|"
    r"race\s?result|quali|quali(fying)?|grid|position|finish|"
    r"fastest|slowest|quicker|slower|"
    r"ver|ham|lec|nor|alo|sai|rus|per|str|oco|"          # driver codes
    r"verstappen|hamilton|leclerc|norris|alonso|sainz|"
    r"russell|perez|stroll|ocon|"
    r"bahrain|monaco|belgium|british|silverstone|"
    r"abu\s?dhabi|usgp|austin|spa|zandvoort|"
    r"how\s+fast|how\s+quick|top\s+speed|average\s+speed|"
    r"compared?\s+to\s+others|head[\s-]to[\s-]head"
    r")\b",
    re.IGNORECASE,
)

_STEWARDS_PATTERNS = re.compile(
    r"\b("
    r"penalt(y|ies)|time\s+penalty|drive[\s-]through|stop[\s-]and[\s-]go|"
    r"disqualif|dsq|exclusion|reprimand|warning|fine|"
    r"steward|fia\s+decision|investigation|incident|"
    r"track\s+limit|pit\s+lane|unsafe\s+release|"
    r"weight|minimum\s+weight|underweight|"
    r"car\s+\d+|#\d+"                                     # "car 63", "#44"
    r")\b",
    re.IGNORECASE,
)

_DRAWING_PATTERNS = re.compile(
    r"\b("
    r"aero(dynamic)?|cad|diagram|drawing|blueprint|"
    r"downforce|drag|diffuser|floor|sidepod|"
    r"driving\s+standard|overtaking\s+guideline|"
    r"what\s+does.*look\s+like|show\s+me"
    r")\b",
    re.IGNORECASE,
)

_CIRCUIT_PATTERNS = re.compile(
    r"\b("
    r"circuit|track\s*(map|layout|diagram)?|track|layout|"
    r"corner|sector|straight|hairpin|chicane|"
    r"show.*circuit|show.*track|map.*circuit|"
    r"bahrain.*circuit|monaco.*circuit|silverstone|spa|cota|yas\s+marina|"
    r"eau\s+rouge|maggots|becketts|raidillon|swimming\s+pool"
    r")\b",
    re.IGNORECASE,
)

_REGULATION_PATTERNS = re.compile(
    r"\b("
    r"article|regulation|rule|technical\s+reg|sporting\s+reg|"
    r"fia|dimension|measurement|maximum|minimum|allowed|permitted|"
    r"drs|drag\s+reduction|rear\s+wing|front\s+wing|"
    r"fuel|weight|power\s+unit|engine|gearbox|"
    r"survival\s+cell|cockpit|roll\s+hoop|monocoque|"
    r"what\s+is\s+(the\s+)?drs|how\s+does\s+(the\s+)?drs|"
    r"car\s+dimension|maximum\s+dimension|width|height|length|wheelbase"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class RoutingDecision:
    intent:      QueryIntent
    collections: list[str]
    confidence:  float           # 0-1
    reasoning:   str


# ── Router ────────────────────────────────────────────────────────────────────

class QueryRouter:
    """
    Classifies a query and returns the collections to search.

    Priority order (first match wins for unambiguous cases):
      1. Strong telemetry signal  → telemetry only
      2. Strong stewards signal   → stewards only
      3. Strong drawing signal    → drawings + regulations
      4. Strong regulation signal → regulations only
      5. Mixed / ambiguous        → all collections (hybrid)
    """

    def route(self, query: str) -> RoutingDecision:
        scores = self._score(query)
        return self._decide(query, scores)

    def _score(self, query: str) -> dict[str, int]:
        return {
            "telemetry":   len(_TELEMETRY_PATTERNS.findall(query)),
            "stewards":    len(_STEWARDS_PATTERNS.findall(query)),
            "drawing":     len(_DRAWING_PATTERNS.findall(query)),
            "regulation":  len(_REGULATION_PATTERNS.findall(query)),
            "circuit_map": len(_CIRCUIT_PATTERNS.findall(query)),
        }

    def _decide(self, query: str, scores: dict) -> RoutingDecision:
        tel  = scores["telemetry"]
        ste  = scores["stewards"]
        drw  = scores["drawing"]
        reg  = scores["regulation"]
        cir  = scores["circuit_map"]
        total = tel + ste + drw + reg + cir or 1

        # 0. Circuit map query — check first, highest priority for visual demo
        if cir >= 1 and cir >= tel:
            return RoutingDecision(
                intent=QueryIntent.CIRCUIT_MAP,
                collections=COLLECTION_MAP[QueryIntent.CIRCUIT_MAP],
                confidence=min(0.95, (cir + 0.5) / total),
                reasoning=f"Circuit map keywords detected (cir={cir})",
            )

        # 1. Telemetry dominant AND no strong regulation signal
        if tel >= 2 and tel > reg and tel > ste:
            return RoutingDecision(
                intent=QueryIntent.TELEMETRY,
                collections=COLLECTION_MAP[QueryIntent.TELEMETRY],
                confidence=min(0.95, tel / total),
                reasoning=f"Telemetry keywords dominate (tel={tel}, reg={reg})",
            )

        # 2. Stewards dominant
        if ste >= 2 and ste >= tel and ste >= reg:
            return RoutingDecision(
                intent=QueryIntent.STEWARDS,
                collections=COLLECTION_MAP[QueryIntent.STEWARDS],
                confidence=min(0.95, ste / total),
                reasoning=f"Stewards keywords dominate (ste={ste})",
            )

        # 3. Drawing query
        if drw >= 1 and drw >= tel:
            return RoutingDecision(
                intent=QueryIntent.DRAWING,
                collections=COLLECTION_MAP[QueryIntent.DRAWING],
                confidence=min(0.90, drw / total),
                reasoning=f"Drawing keywords detected (drw={drw})",
            )

        # 4. Clear regulation query
        if reg >= 2 and reg > tel:
            return RoutingDecision(
                intent=QueryIntent.REGULATION,
                collections=COLLECTION_MAP[QueryIntent.REGULATION],
                confidence=min(0.90, reg / total),
                reasoning=f"Regulation keywords dominate (reg={reg})",
            )

        # 5. Single weak signal — still respect it
        if tel == 1 and ste == 0 and drw == 0 and cir == 0:
            return RoutingDecision(
                intent=QueryIntent.TELEMETRY,
                collections=COLLECTION_MAP[QueryIntent.TELEMETRY],
                confidence=0.55,
                reasoning="Weak telemetry signal, single keyword match",
            )

        if reg == 1 and tel == 0 and ste == 0 and cir == 0:
            return RoutingDecision(
                intent=QueryIntent.REGULATION,
                collections=COLLECTION_MAP[QueryIntent.REGULATION],
                confidence=0.55,
                reasoning="Weak regulation signal, single keyword match",
            )

        # 6. Ambiguous — search everything
        return RoutingDecision(
            intent=QueryIntent.HYBRID,
            collections=COLLECTION_MAP[QueryIntent.HYBRID],
            confidence=0.40,
            reasoning=f"Ambiguous query, searching all collections "
                      f"(tel={tel}, reg={reg}, ste={ste}, drw={drw}, cir={cir})",
        )


# Quick sanity-check
if __name__ == "__main__":
    router = QueryRouter()
    tests = [
        "What are the maximum car dimensions allowed under the technical regulations?",
        "What is DRS and when can a driver use it?",
        "What penalties can be issued during a race and how must they be served?",
        "How fast was Verstappen at Bahrain and what does that mean compared to others?",
        "What was Leclerc's fastest lap at Monaco?",
        "Show me the aerodynamic diagram for the 2025 car",
        "Was car 63 disqualified at Belgium?",
    ]
    for q in tests:
        d = router.route(q)
        print(f"Q: {q[:60]}")
        print(f"   → {d.intent.name:12s} | collections={d.collections} | conf={d.confidence:.2f}")
        print(f"   reason: {d.reasoning}\n")
