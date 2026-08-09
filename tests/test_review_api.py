"""Human review, end to end over HTTP.

`test_graph_persistence.py` proves the graph pauses and resumes. These prove the
*service* does — that a reviewer with nothing but curl can see what needs deciding,
decide it one item at a time, and get a matrix back.

The gap between those two matters. The API and the graph disagree about shape: a
graph resumes exactly once with one payload, while reviewers submit verdicts
individually over an indeterminate period. Everything here exercises the layer that
reconciles that.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from chorus.api.main import create_app
from chorus.config import get_settings
from chorus.models.classifiers import FakeClassifier

AUTH = {"X-API-Key": "test-key"}
SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


@pytest.fixture
def client(settings, fake_models) -> Iterator[TestClient]:
    # Judge nothing as covering, so every objective lands `unresolved` and the whole
    # review path is exercised rather than skipped.
    fake_models.set_classifier(FakeClassifier(default=("does_not_cover", 0.2, "unsure")))

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def wait_for_status(client: TestClient, run_id: str, target: set[str], timeout: float = 30.0):
    """Poll until the run reaches one of `target`.

    Runs execute in a background task, so the API is asynchronous by design — a test
    that read the status once would be testing the scheduler, not the endpoint.
    """
    deadline = time.time() + timeout
    body = {}
    while time.time() < deadline:
        body = client.get(f"/runs/{run_id}", headers=AUTH).json()
        if body["status"] in target:
            return body
        time.sleep(0.2)
    raise AssertionError(f"run stayed at {body.get('status')!r}, never reached {target}")


@pytest.fixture
def paused_run(client: TestClient) -> tuple[TestClient, str]:
    """A course with the real fixtures, run until it parks at review."""
    course_id = client.post(
        "/courses", json={"code": "CS3011", "title": "Database Systems"}, headers=AUTH
    ).json()["id"]

    for name, doc_type, year in (
        ("syllabus.txt", "syllabus", None),
        ("materials.txt", "material", None),
        ("paper_2025.txt", "paper", 2025),
    ):
        data = {"doc_type": doc_type}
        if year:
            data["year"] = str(year)
        response = client.post(
            f"/courses/{course_id}/documents",
            files={"file": (name, (SAMPLES / name).read_bytes(), "text/plain")},
            data=data,
            headers=AUTH,
        )
        assert response.status_code == 201

    run_id = client.post("/runs", json={"course_id": course_id}, headers=AUTH).json()["id"]
    wait_for_status(client, run_id, {"awaiting_review", "complete", "failed"})
    return client, run_id


# -- reaching review -------------------------------------------------------
def test_a_run_parks_at_awaiting_review(paused_run) -> None:
    client, run_id = paused_run

    assert client.get(f"/runs/{run_id}", headers=AUTH).json()["status"] == "awaiting_review"


def test_review_lists_items_with_the_evidence_to_decide_them(paused_run) -> None:
    """An objective's text alone cannot settle "was this assessed?"."""
    client, run_id = paused_run

    body = client.get(f"/runs/{run_id}/review", headers=AUTH).json()

    assert body["items"], "something should be awaiting a decision"
    assert body["outstanding"] == len(body["items"])

    item = body["items"][0]
    assert item["objective_id"]
    assert item["text"]
    assert item["decided"] is False
    # Evidence travels with the item, and carries where it came from.
    hits = item["material_hits"] + item["paper_hits"]
    assert hits, "a reviewer needs the retrieved evidence"
    assert any(h.get("text_snippet") for h in hits)


def test_objectives_endpoint_reads_live_checkpoint_state(paused_run) -> None:
    """While a run is in flight the checkpoint is the authority, not the database."""
    client, run_id = paused_run

    objectives = client.get(f"/runs/{run_id}/objectives", headers=AUTH).json()

    assert len(objectives) > 5, "the sample syllabus decomposes into several objectives"
    assert all(o["verdict"] == "unresolved" for o in objectives)


def test_matrix_is_withheld_until_the_run_finishes(paused_run) -> None:
    client, run_id = paused_run

    assert client.get(f"/runs/{run_id}/matrix", headers=AUTH).status_code == 409


# -- submitting decisions --------------------------------------------------
def test_submitting_a_verdict_marks_the_item_decided(paused_run) -> None:
    client, run_id = paused_run
    items = client.get(f"/runs/{run_id}/review", headers=AUTH).json()["items"]
    objective_id = items[0]["objective_id"]

    response = client.post(
        f"/runs/{run_id}/review/{objective_id}",
        json={"verdict": "tested_not_taught", "note": "Q5 assesses it; week 10 not delivered"},
        headers=AUTH,
    )

    assert response.status_code == 201
    assert response.json()["verdict"] == "tested_not_taught"

    body = client.get(f"/runs/{run_id}/review", headers=AUTH).json()
    decided = {i["objective_id"]: i["decided"] for i in body["items"]}
    assert decided[objective_id] is True
    assert body["outstanding"] == len(items) - 1


def test_resubmitting_overwrites_rather_than_duplicating(paused_run) -> None:
    """A reviewer is allowed to change their mind before resuming."""
    client, run_id = paused_run
    objective_id = client.get(f"/runs/{run_id}/review", headers=AUTH).json()["items"][0][
        "objective_id"
    ]

    for verdict in ("taught_and_tested", "tested_not_taught"):
        client.post(
            f"/runs/{run_id}/review/{objective_id}",
            json={"verdict": verdict},
            headers=AUTH,
        )

    resumed = client.post(f"/runs/{run_id}/resume", headers=AUTH).json()
    assert resumed["resumed_with"][objective_id] == "tested_not_taught"


def test_an_invalid_verdict_is_rejected(paused_run) -> None:
    client, run_id = paused_run
    objective_id = client.get(f"/runs/{run_id}/review", headers=AUTH).json()["items"][0][
        "objective_id"
    ]

    response = client.post(
        f"/runs/{run_id}/review/{objective_id}",
        json={"verdict": "probably_fine"},
        headers=AUTH,
    )

    assert response.status_code == 422


# -- resuming --------------------------------------------------------------
def test_resume_applies_human_verdicts_and_completes(paused_run) -> None:
    client, run_id = paused_run
    items = client.get(f"/runs/{run_id}/review", headers=AUTH).json()["items"]
    chosen = items[0]["objective_id"]

    client.post(
        f"/runs/{run_id}/review/{chosen}",
        json={"verdict": "tested_not_taught", "note": "never taught"},
        headers=AUTH,
    )
    assert client.post(f"/runs/{run_id}/resume", headers=AUTH).status_code == 200

    wait_for_status(client, run_id, {"complete", "failed"})
    matrix = client.get(f"/runs/{run_id}/matrix", headers=AUTH).json()

    row = next(r for r in matrix["objectives"] if r["objective_id"] == chosen)
    assert row["verdict"] == "tested_not_taught"
    assert row["human_override"] is True, "the matrix must say a person decided this"


def test_undecided_objectives_stay_unresolved(paused_run) -> None:
    """An honest `unresolved` beats a guess in a document handed to an accreditor."""
    client, run_id = paused_run
    items = client.get(f"/runs/{run_id}/review", headers=AUTH).json()["items"]
    decided, undecided = items[0]["objective_id"], items[1]["objective_id"]

    client.post(
        f"/runs/{run_id}/review/{decided}", json={"verdict": "taught_and_tested"}, headers=AUTH
    )
    client.post(f"/runs/{run_id}/resume", headers=AUTH)
    wait_for_status(client, run_id, {"complete", "failed"})

    matrix = client.get(f"/runs/{run_id}/matrix", headers=AUTH).json()
    rows = {r["objective_id"]: r for r in matrix["objectives"]}

    assert rows[undecided]["verdict"] == "unresolved"
    assert rows[undecided]["human_override"] is False


def test_resuming_with_no_decisions_still_completes(paused_run) -> None:
    """Reachable, and it used to hang forever.

    A falsy resume payload reads to LangGraph as "no value supplied", so a bare
    `Command(resume={})` restarted the node and interrupted again — leaving the run
    parked in `awaiting_review` with no error. `resume_payload` wraps it.
    """
    client, run_id = paused_run

    assert client.post(f"/runs/{run_id}/resume", headers=AUTH).status_code == 200

    body = wait_for_status(client, run_id, {"complete", "failed"})
    assert body["status"] == "complete"


def test_resume_is_rejected_once_the_run_is_complete(paused_run) -> None:
    client, run_id = paused_run
    client.post(f"/runs/{run_id}/resume", headers=AUTH)
    wait_for_status(client, run_id, {"complete", "failed"})

    response = client.post(f"/runs/{run_id}/resume", headers=AUTH)

    assert response.status_code == 409


def test_csv_export_is_available_after_completion(paused_run) -> None:
    client, run_id = paused_run
    client.post(f"/runs/{run_id}/resume", headers=AUTH)
    wait_for_status(client, run_id, {"complete", "failed"})

    response = client.get(f"/runs/{run_id}/matrix.csv", headers=AUTH)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")

    lines = response.text.strip().splitlines()
    matrix = client.get(f"/runs/{run_id}/matrix", headers=AUTH).json()
    assert len(lines) == len(matrix["objectives"]) + 1, "one header plus one row each"


def test_unknown_run_is_404(client: TestClient) -> None:
    assert client.get("/runs/nope/review", headers=AUTH).status_code == 404
    assert client.post("/runs/nope/resume", headers=AUTH).status_code == 404
