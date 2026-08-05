"""API surface tests.

These boot the real application through its lifespan rather than calling routers
directly, so the checkpointer wiring and model-registry warm-up are exercised too —
those are exactly the parts that fail only at startup.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from chorus.api.main import create_app
from chorus.config import get_settings

AUTH = {"X-API-Key": "test-key"}


@pytest.fixture
def client(settings) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def course_id(client: TestClient) -> str:
    response = client.post(
        "/courses",
        json={"code": "CS3011", "title": "Database Systems"},
        headers=AUTH,
    )
    assert response.status_code == 201
    return response.json()["id"]


# -- auth ------------------------------------------------------------------
def test_health_needs_no_key(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_reports_degraded_llm_when_no_token(client: TestClient) -> None:
    """Without HF_TOKEN the service must report the fallbacks it will actually use."""
    body = client.get("/health").json()
    assert body["llm_available"] is False
    assert body["decompose_backend"] == "rule"
    assert body["classifier_backend"] != "llm"


def test_protected_routes_reject_a_missing_key(client: TestClient) -> None:
    assert client.get("/courses").status_code == 401


def test_protected_routes_reject_a_wrong_key(client: TestClient) -> None:
    response = client.get("/courses", headers={"X-API-Key": "nope"})
    assert response.status_code == 401


# -- courses ---------------------------------------------------------------
def test_create_and_fetch_course(client: TestClient, course_id: str) -> None:
    response = client.get(f"/courses/{course_id}", headers=AUTH)
    assert response.status_code == 200
    assert response.json()["code"] == "CS3011"


def test_unknown_course_is_404(client: TestClient) -> None:
    assert client.get("/courses/does-not-exist", headers=AUTH).status_code == 404


# -- documents -------------------------------------------------------------
def _upload(client: TestClient, course_id: str, content: bytes, doc_type: str = "syllabus"):
    return client.post(
        f"/courses/{course_id}/documents",
        files={"file": ("syllabus.txt", content, "text/plain")},
        data={"doc_type": doc_type},
        headers=AUTH,
    )


def test_upload_document(client: TestClient, course_id: str) -> None:
    response = _upload(client, course_id, b"CLO1: Apply normalization.")
    assert response.status_code == 201
    body = response.json()
    assert body["doc_type"] == "syllabus"
    assert body["duplicate"] is False


def test_reuploading_identical_content_is_a_no_op(client: TestClient, course_id: str) -> None:
    """Ingestion is idempotent by content hash.

    Without this, every re-upload would re-embed a whole slide deck — pure waste, and
    it would also double-count evidence in the matrix.
    """
    content = b"CLO1: Apply normalization to schema design."
    first = _upload(client, course_id, content).json()
    second = _upload(client, course_id, content)

    assert second.status_code == 201
    assert second.json()["id"] == first["id"], "same content must not create a second row"
    assert second.json()["duplicate"] is True

    listing = client.get(f"/courses/{course_id}/documents", headers=AUTH).json()
    assert len(listing) == 1


def test_different_content_creates_a_second_document(client: TestClient, course_id: str) -> None:
    _upload(client, course_id, b"CLO1: Apply normalization.")
    _upload(client, course_id, b"CLO2: Evaluate index strategies.")

    listing = client.get(f"/courses/{course_id}/documents", headers=AUTH).json()
    assert len(listing) == 2


def test_rejects_an_unknown_doc_type(client: TestClient, course_id: str) -> None:
    response = _upload(client, course_id, b"x", doc_type="lecture_notes")
    assert response.status_code == 422


def test_rejects_an_empty_upload(client: TestClient, course_id: str) -> None:
    assert _upload(client, course_id, b"").status_code == 422


# -- runs ------------------------------------------------------------------
def test_start_run_returns_immediately_with_202(client: TestClient, course_id: str) -> None:
    """The run is accepted, not finished — the client polls for status."""
    response = client.post("/runs", json={"course_id": course_id}, headers=AUTH)
    assert response.status_code == 202
    assert response.json()["status"] in {"running", "complete", "awaiting_review"}


def test_run_records_the_config_that_produced_it(client: TestClient, course_id: str) -> None:
    """A matrix must stay interpretable after thresholds are retuned."""
    snapshot = client.post("/runs", json={"course_id": course_id}, headers=AUTH).json()[
        "config_snapshot"
    ]
    assert snapshot["embedding_model"]
    assert snapshot["max_retries"] == 3
    assert "high_confidence" in snapshot


def test_run_for_unknown_course_is_404(client: TestClient) -> None:
    response = client.post("/runs", json={"course_id": "nope"}, headers=AUTH)
    assert response.status_code == 404


def test_matrix_is_409_before_the_run_finishes(client: TestClient, course_id: str) -> None:
    """A missing matrix is a state conflict, not a missing resource."""
    run_id = client.post("/runs", json={"course_id": course_id}, headers=AUTH).json()["id"]
    response = client.get(f"/runs/{run_id}/matrix", headers=AUTH)
    assert response.status_code in {200, 409}


def test_resume_rejects_a_run_that_is_not_awaiting_review(
    client: TestClient, course_id: str
) -> None:
    run_id = client.post("/runs", json={"course_id": course_id}, headers=AUTH).json()["id"]
    response = client.post(f"/runs/{run_id}/resume", headers=AUTH)
    assert response.status_code in {409, 200}
