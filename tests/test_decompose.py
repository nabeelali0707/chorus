"""Rule-based decomposition.

This is the fallback path, so it must work with no token, no model, and no network.
It is also the path most able to fail *quietly*: an outcome left compound produces an
objective that cannot be answered yes or no, and the pipeline will still hand back a
confident verdict about it.
"""

from __future__ import annotations

from pathlib import Path

from chorus.decompose import decompose_syllabus, split_outcome

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def texts(outcome: str) -> list[str]:
    return [text for text, _ in split_outcome(outcome)]


# -- the brief's worked example -------------------------------------------
def test_briefs_example_splits_into_three_claims() -> None:
    """"Understand and apply normalization to design schemas" is three claims.

    Understanding normalization, applying it, and designing schemas are separately
    assessable — an exam can test one and ignore the others.
    """
    result = texts("Understand and apply normalization to design schemas")

    assert result == [
        "Understand normalization",
        "Apply normalization",
        "Design schemas",
    ]


def test_bloom_levels_are_tagged_per_verb() -> None:
    levels = dict(
        (text, level)
        for text, level in split_outcome("Understand and apply normalization to design schemas")
    )

    assert levels["Understand normalization"] == "understand"
    assert levels["Apply normalization"] == "apply"
    assert levels["Design schemas"] == "create"


# -- the two coordination patterns ----------------------------------------
def test_verbs_with_their_own_objects_split_independently() -> None:
    """"V1 O1 and V2 O2" is two claims about two different things."""
    assert texts("Explain the relational model and apply relational algebra") == [
        "Explain the relational model",
        "Apply relational algebra",
    ]


def test_verbs_sharing_one_object_distribute_it() -> None:
    """"V1 and V2 O" is two claims about the same thing.

    Splitting this like the previous case would yield a bare "Understand", which is
    not assessable — the bare verb is precisely how the two patterns are told apart.
    """
    assert texts("Understand and apply normalization") == [
        "Understand normalization",
        "Apply normalization",
    ]


def test_three_coordinated_verbs() -> None:
    assert texts("Define, describe and use functional dependencies") == [
        "Define functional dependencies",
        "Describe functional dependencies",
        "Use functional dependencies",
    ]


# -- conservatism ----------------------------------------------------------
def test_does_not_split_a_plain_conjunction_of_nouns() -> None:
    """"update and insertion anomalies" is one thing, not two claims.

    Splitting on every "and" is the obvious implementation and it is wrong; the
    conjunction must be followed by a verb to count as a boundary.
    """
    assert texts("Design schemas free of update and insertion anomalies") == [
        "Design schemas free of update and insertion anomalies"
    ]


def test_noun_verb_ambiguity_does_not_cause_a_false_split() -> None:
    """"to query design" is a noun phrase, not an infinitive.

    Regression guard: adding "query" to the verb list split this into "...algebra"
    plus a meaningless "Query design".
    """
    assert texts("Apply relational algebra to query design") == [
        "Apply relational algebra to query design"
    ]


def test_outcome_without_a_recognised_verb_passes_through() -> None:
    """Under-split rather than mangle: a coarse objective is a weaker audit, a
    mangled one is confident nonsense."""
    assert texts("The relational model and its properties") == [
        "The relational model and its properties"
    ]


def test_strips_outcome_numbering() -> None:
    assert texts("CLO2: Apply normalization to schema design") == [
        "Apply normalization to schema design"
    ]
    assert texts("- Evaluate index structures") == ["Evaluate index structures"]
    assert texts("3. Evaluate index structures") == ["Evaluate index structures"]


# -- whole syllabus --------------------------------------------------------
def test_decomposes_the_sample_syllabus() -> None:
    objectives = decompose_syllabus((SAMPLES / "syllabus.txt").read_text(encoding="utf-8"))
    claims = [o.text for o in objectives]

    # Five compound outcomes must yield more than five atomic claims.
    assert len(objectives) > 5

    assert "Understand normalization" in claims
    assert "Apply normalization" in claims
    # CLO5 is the planted tested_not_taught case, so it must survive decomposition.
    assert "Describe transaction isolation levels" in claims
    assert "Diagnose concurrency anomalies" in claims


def test_skips_headers_and_boilerplate() -> None:
    objectives = decompose_syllabus((SAMPLES / "syllabus.txt").read_text(encoding="utf-8"))
    claims = [o.text.lower() for o in objectives]

    assert not any("course learning outcomes" in c for c in claims)
    assert not any("students will be able to" in c for c in claims)
    assert not any(c.startswith("cs3011") for c in claims)


def test_identical_claims_are_not_audited_twice() -> None:
    """The same claim under two outcomes would otherwise double-count in the matrix."""
    objectives = decompose_syllabus(
        "CLO1: Apply normalization to schema design\nCLO2: Apply normalization to schema design"
    )

    assert len(objectives) == 1


def test_every_objective_keeps_its_source_line() -> None:
    """A reviewer disputing a verdict needs to see the outcome it came from."""
    objectives = decompose_syllabus((SAMPLES / "syllabus.txt").read_text(encoding="utf-8"))

    assert all(o.source_line for o in objectives)
    understand = next(o for o in objectives if o.text == "Understand normalization")
    assert "CLO2" in understand.source_line
