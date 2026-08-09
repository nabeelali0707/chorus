"""Matrix export: CSV must agree with JSON.

Both are rendered from the same `matrix` dict, so this is close to structurally
guaranteed — but "the CSV disagrees with the JSON" is exactly the class of bug that
survives all the way into a printed accreditation report, so it is pinned anyway.
"""

from __future__ import annotations

import csv
import io

from chorus.graph.nodes.compile import (
    MATRIX_CSV_COLUMNS,
    compile_matrix,
    matrix_to_csv,
)


def build_matrix() -> dict:
    return compile_matrix(
        {
            "run_id": "r1",
            "course_id": "c1",
            "objectives": [
                {
                    "objective_id": "OBJ001",
                    "text": "Apply normalization",
                    "bloom_level": "apply",
                    "verdict": "taught_and_tested",
                    "confidence": 0.9123,
                    "reasoning": "materials: covered; papers: assessed",
                    "human_override": False,
                    "material_hits": [{"text_snippet": "Week 4"}],
                    "paper_hits": [
                        {"text_snippet": "Q2", "question_number": "2"},
                        {"text_snippet": "Q3", "question_number": "3"},
                    ],
                },
                {
                    "objective_id": "OBJ002",
                    "text": "Describe transaction isolation levels",
                    "bloom_level": "remember",
                    "verdict": "tested_not_taught",
                    "confidence": 0.75,
                    "reasoning": "materials: no coverage; papers: assessed",
                    "human_override": True,
                    "material_hits": [],
                    "paper_hits": [{"text_snippet": "Q5", "question_number": "5"}],
                },
            ],
        }
    )["matrix"]


def parse_csv(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text)))


def test_csv_has_a_row_per_objective() -> None:
    matrix = build_matrix()
    rows = parse_csv(matrix_to_csv(matrix))

    assert len(rows) == len(matrix["objectives"])


def test_csv_matches_json_field_for_field() -> None:
    matrix = build_matrix()
    rows = parse_csv(matrix_to_csv(matrix))

    for json_row, csv_row in zip(matrix["objectives"], rows, strict=True):
        assert csv_row["objective_id"] == json_row["objective_id"]
        assert csv_row["text"] == json_row["text"]
        assert csv_row["bloom_level"] == json_row["bloom_level"]
        assert csv_row["verdict"] == json_row["verdict"]
        assert float(csv_row["confidence"]) == round(json_row["confidence"], 4)
        assert (csv_row["human_override"] == "true") == json_row["human_override"]
        assert int(csv_row["material_evidence_count"]) == len(json_row["material_evidence"])
        assert int(csv_row["paper_evidence_count"]) == len(json_row["paper_evidence"])
        assert csv_row["reasoning"] == json_row["reasoning"]


def test_csv_cites_the_questions_that_assessed_each_objective() -> None:
    """The most useful cell in the export: turns "assessed" into a citation."""
    rows = parse_csv(matrix_to_csv(build_matrix()))

    assert rows[0]["assessed_by"] == "Q2, Q3"
    assert rows[1]["assessed_by"] == "Q5"


def test_csv_records_which_cells_a_human_decided() -> None:
    """A reviewer is entitled to know which verdicts were the machine's."""
    rows = parse_csv(matrix_to_csv(build_matrix()))

    assert rows[0]["human_override"] == "false"
    assert rows[1]["human_override"] == "true"


def test_summary_counts_match_the_rows() -> None:
    matrix = build_matrix()

    counted: dict[str, int] = {}
    for row in matrix["objectives"]:
        counted[row["verdict"]] = counted.get(row["verdict"], 0) + 1

    assert matrix["summary"] == counted


def test_header_is_stable() -> None:
    """Downstream spreadsheets bind to column names; reordering silently breaks them."""
    rows = matrix_to_csv(build_matrix()).splitlines()

    assert rows[0].split(",") == list(MATRIX_CSV_COLUMNS)


def test_text_containing_commas_survives_the_round_trip() -> None:
    """Objectives routinely contain commas; naive joining would corrupt the export."""
    matrix = compile_matrix(
        {
            "run_id": "r1",
            "course_id": "c1",
            "objectives": [
                {
                    "objective_id": "OBJ001",
                    "text": 'Define, describe and use "functional dependencies"',
                    "verdict": "taught_and_tested",
                    "confidence": 0.5,
                    "human_override": False,
                    "material_hits": [],
                    "paper_hits": [],
                }
            ],
        }
    )["matrix"]

    rows = parse_csv(matrix_to_csv(matrix))

    assert rows[0]["text"] == 'Define, describe and use "functional dependencies"'


def test_empty_matrix_still_emits_a_header() -> None:
    """A run with no objectives must produce a valid file, not an empty one."""
    matrix = compile_matrix({"run_id": "r1", "course_id": "c1", "objectives": []})["matrix"]

    output = matrix_to_csv(matrix)

    assert output.strip() == ",".join(MATRIX_CSV_COLUMNS)
    assert matrix["summary"] == {}
