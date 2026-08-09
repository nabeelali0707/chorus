"""Rule-based decomposition of a syllabus into atomic learning objectives.

The split that matters is of *compound* outcomes. Taking the brief's example:

    "Understand and apply normalization to design schemas"

that is three testable claims, not one - understand normalization, apply
normalization, design schemas. Left whole, the question "is this assessed?" has no
answer, because part of it may be assessed and part not, and whichever verdict the
system picks is wrong about the other half.

The algorithm is three passes over each outcome:

1. Split at ``to <bloom-verb>`` boundaries. An infinitive introduces a distinct
   claim with its own object ("...to design schemas").
2. Split at ``and/or <bloom-verb>``. Two coordination patterns look alike and mean
   different things, so they are disambiguated by whether a segment is a bare verb:

       "Explain the model and apply algebra"   -> V1 O1 + V2 O2, two independent claims
       "Understand and apply normalization"    -> V1 + V2 sharing one object

   Splitting the second as though it were the first yields a bare "Understand",
   which is not assessable - so a bare-verb segment is the signal to re-read the
   clause as coordinated verbs over a shared object.
3. Emit one objective per verb, attaching the shared object where there is one.

Everything here is deliberately conservative: when a pattern is not recognised the
outcome passes through whole. An objective that is too coarse is merely a weaker
audit; one that is mangled produces confident nonsense.

This is the fallback path and must always work - it is what runs when no HF token is
configured. See `chorus.graph.nodes.decompose`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from chorus.log import get_logger

logger = get_logger(__name__)

# Bloom's revised taxonomy. Used both to tag a level and, more importantly, to find
# verb boundaries - splitting on every "and" would wreck "schemas free of update and
# insertion anomalies", which is one claim, not two.
BLOOM_VERBS: dict[str, str] = {
    # remember
    "define": "remember", "describe": "remember", "identify": "remember",
    "list": "remember", "name": "remember", "recall": "remember",
    "recognise": "remember", "recognize": "remember", "state": "remember",
    # understand
    "classify": "understand", "compare": "understand", "discuss": "understand",
    "explain": "understand", "illustrate": "understand", "interpret": "understand",
    "summarise": "understand", "summarize": "understand", "understand": "understand",
    # apply
    "apply": "apply", "calculate": "apply", "compute": "apply", "demonstrate": "apply",
    "execute": "apply", "implement": "apply", "map": "apply",
    "solve": "apply", "use": "apply", "write": "apply",
    # Deliberately absent: "query" and "test". Words that are both noun and verb cause
    # false splits, because splitting keys on "to <verb>" - "apply relational algebra
    # to query design" is one claim, but a "query" verb cuts it into "...algebra" plus
    # a meaningless "Query design", and "apply it to test data" would break the same
    # way. Adding a verb has a cost; prefer under-splitting to mangling.
    # analyse
    "analyse": "analyse", "analyze": "analyse", "diagnose": "analyse",
    "differentiate": "analyse", "distinguish": "analyse", "examine": "analyse",
    # evaluate
    "appraise": "evaluate", "argue": "evaluate", "assess": "evaluate",
    "critique": "evaluate", "evaluate": "evaluate", "judge": "evaluate",
    "justify": "evaluate", "estimate": "evaluate",
    # create
    "build": "create", "construct": "create", "create": "create", "design": "create",
    "develop": "create", "formulate": "create", "model": "create", "produce": "create",
}

_VERB_ALTERNATION = "|".join(sorted(BLOOM_VERBS, key=len, reverse=True))

# "CLO1:", "LO 2 -", "1.", "a)", "-", "*"
_OUTCOME_PREFIX = re.compile(
    r"^\s*(?:(?:CLO|LO|PLO)\s*\d+\s*[:.)-]?|\d{1,2}\s*[.)]|[a-z]\s*[.)]|[-*•])\s*",
    re.IGNORECASE,
)

# An infinitive introducing a new claim: "... to design schemas"
_INFINITIVE_SPLIT = re.compile(rf"\s+to\s+(?=(?:{_VERB_ALTERNATION})\b)", re.IGNORECASE)

# A coordination introducing a new claim: "... and apply relational algebra".
# Whether this is two claims or one shared object is decided after splitting, by
# looking for a bare-verb segment - see `split_outcome`.
_COORDINATION_SPLIT = re.compile(
    rf"\s*,?\s+(?:and|or)\s+(?=(?:{_VERB_ALTERNATION})\b)", re.IGNORECASE
)

# Leading coordinated verbs: "Understand and apply X", "Define, describe and use X"
_LEADING_VERBS = re.compile(
    rf"^\s*((?:(?:{_VERB_ALTERNATION})\b[\s,]*(?:and|or|,)?\s*)+)(.*)$",
    re.IGNORECASE,
)
_VERB_TOKEN = re.compile(rf"\b({_VERB_ALTERNATION})\b", re.IGNORECASE)

# Lines that are headers or boilerplate rather than outcomes.
_NOISE = re.compile(
    r"^\s*(course\s+learning\s+outcomes?|learning\s+outcomes?|on\s+successful\s+completion"
    r"|students?\s+will\s+be\s+able\s+to|by\s+the\s+end\s+of\s+this\s+course)\b",
    re.IGNORECASE,
)


@dataclass
class Objective:
    """One atomic, individually answerable learning objective."""

    text: str
    bloom_level: str | None
    source_line: str

    def __post_init__(self) -> None:
        self.text = self.text.strip().rstrip(",;")


def _looks_like_outcome(line: str) -> bool:
    """Whether a line states an outcome rather than being a heading or course code."""
    stripped = line.strip()
    if len(stripped) < 12:
        return False
    if _NOISE.match(stripped):
        return False
    # An outcome has to contain a verb we can act on; without one there is nothing
    # to assess, and the line is almost certainly a title or a table header.
    return bool(_VERB_TOKEN.search(stripped))


def _bloom_level(verb: str) -> str | None:
    return BLOOM_VERBS.get(verb.lower())


def _split_shared_object(clause: str) -> list[tuple[str, str | None]] | None:
    """Read a clause as coordinated verbs over one shared object.

    Returns None when the clause does not fit that shape.
    """
    match = _LEADING_VERBS.match(clause)
    if not match:
        return None

    verb_run, remainder = match.group(1), match.group(2).strip()
    verbs = _VERB_TOKEN.findall(verb_run)
    if len(verbs) < 2 or not remainder:
        return None

    return [(f"{verb.capitalize()} {remainder}", _bloom_level(verb)) for verb in verbs]


def _as_claim(segment: str) -> tuple[str, str | None]:
    """Turn one segment into a (text, bloom_level) claim."""
    verbs = _VERB_TOKEN.findall(segment)
    level = _bloom_level(verbs[0]) if verbs else None
    return segment[:1].upper() + segment[1:], level


def _is_objectless(segment: str) -> bool:
    """Whether a segment is only verbs, with nothing to act on.

    Covers "Understand" and equally "Define, describe" - a comma-separated verb run
    is just as objectless as a single verb. This is the signal that a coordination
    shared one object rather than joining two independent claims.
    """
    words = [w.strip(",;").lower() for w in segment.split()]
    words = [w for w in words if w and w not in {"and", "or"}]
    return bool(words) and all(w in BLOOM_VERBS for w in words)


def split_outcome(outcome: str) -> list[tuple[str, str | None]]:
    """Split one outcome into (text, bloom_level) claims."""
    outcome = _OUTCOME_PREFIX.sub("", outcome.strip()).strip()
    if not outcome:
        return []

    claims: list[tuple[str, str | None]] = []

    # Pass 1: infinitives introduce separate claims with their own objects.
    for clause in _INFINITIVE_SPLIT.split(outcome):
        clause = clause.strip().rstrip(".")
        if not clause:
            continue

        # Pass 2: coordinated verbs. Split first, then decide what the split meant.
        segments = [s.strip() for s in _COORDINATION_SPLIT.split(clause) if s.strip()]

        if len(segments) > 1 and not any(_is_objectless(s) for s in segments):
            # Every segment carries its own object: independent claims.
            claims.extend(_as_claim(s) for s in segments)
            continue

        # A bare verb appeared, so the coordination shared one object.
        shared = _split_shared_object(clause)
        claims.extend(shared if shared is not None else [_as_claim(clause)])

    return [(text, level) for text, level in claims if len(text.strip()) >= 8]


def decompose_syllabus(text: str) -> list[Objective]:
    """Extract atomic objectives from raw syllabus text."""
    objectives: list[Objective] = []
    seen: set[str] = set()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not _looks_like_outcome(line):
            continue

        for claim_text, level in split_outcome(line):
            key = claim_text.lower().strip()
            if key in seen:
                # The same claim can appear under two outcomes; auditing it twice
                # would double-count it in the matrix.
                continue
            seen.add(key)
            objectives.append(
                Objective(text=claim_text, bloom_level=level, source_line=line)
            )

    logger.info("decompose.rule_based", objectives=len(objectives))
    return objectives
