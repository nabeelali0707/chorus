# Chorus

A curriculum–assessment alignment auditor.

A university department maintains three artefacts separately — a syllabus, teaching
materials, and past papers — and has no mechanical way to check that they agree.
Chorus checks, per learning objective, which of three buckets applies:

| Verdict | Meaning |
| --- | --- |
| `taught_and_tested` | covered in materials and assessed in papers |
| `taught_not_assessed` | taught but never examined |
| `tested_not_taught` | **examined but not covered anywhere in materials** |

The last one is the serious one. The output is a coverage matrix a department can
hand to an accreditation reviewer.

Backend only: a FastAPI service plus a LangGraph pipeline, runnable locally.

## Why it isn't just a similarity search

Coverage is not similarity. An exam question reading

> Given `R(A,B,C)` with these functional dependencies, decompose `R` and justify.

assesses normalization without containing the word. Cosine similarity ranks it low.
So retrieval and classification are deliberately two stages: retrieval finds
candidate evidence, and a separate cross-encoder decides whether a candidate actually
covers or assesses the objective.

## Status

Phase 1 of 6 — skeleton. See [Build phases](#build-phases).

## Requirements

- Python 3.11 or 3.12 (the project pins **3.12**; `uv` will fetch it)
- [`uv`](https://docs.astral.sh/uv/)

## Setup

```bash
uv venv --python 3.12
```

```bash
uv pip install -e ".[dev]"
```

The heavy ML stack (torch, sentence-transformers, ~2.5GB) is a **separate extra**,
not a core dependency:

```bash
uv pip install -e ".[dev,ml]"
```

This split is deliberate. The test suite must load no models and make no network
calls, and keeping torch out of the core dependency set makes that a structural
guarantee rather than a convention — an accidental model import in a unit test fails
at import time instead of quietly downloading 440MB.

The optional LLM path (Phase 6) is a third extra:

```bash
uv pip install -e ".[dev,ml,hf]"
```

## Configuration

Copy `.env.example` to `.env`. Every variable is documented there and every default
is safe for local development. All settings carry the `CHORUS_` prefix except
`HF_TOKEN`, which uses the bare name that `huggingface_hub` itself expects.

Nothing is required to run. In particular, **with `HF_TOKEN` unset the whole system
still works end to end**: decompose falls back to the rule-based splitter and the
classifier falls back to the local cross-encoder. Embeddings and the cross-encoder
are always local via `sentence-transformers` and never call out.

Every threshold, model name, top-k and retry cap lives in
[`chorus/config.py`](chorus/config.py). Nodes contain no magic numbers, and the
values in force are recorded on the run so a matrix stays reproducible after config
drift.

## Running

```bash
uv run uvicorn chorus.api.main:app --reload
```

## Tests

```bash
uv run pytest
```

```bash
uv run ruff check .
```

## Architecture

Two graph levels, because objectives are processed independently and fan out:

```
parent:     ingest -> decompose -> [Send fan-out] -> review -> compile
objective:  retrieve -> classify -> gate -+-> retrieve   (retry, capped)
                                          `-> END
```

The retry cycle lives inside the per-objective subgraph rather than looping across a
`Send` boundary, which keeps the retry cap inside one small compiled unit that can be
tested on its own.

Three notes on things that are easy to get wrong:

- **`RunState["objectives"]` carries a reducer.** Parallel `Send` branches all write
  that field; without `merge_objectives` LangGraph raises `InvalidUpdateError` on the
  second concurrent write. A run with one objective never exercises the path.
- **The `review` node is pure above its `interrupt()`.** LangGraph restarts an
  interrupted node *from the top* on resume, so any write above the call would double.
- **Human verdicts live in the application database, not graph state.** A graph
  resumes once with one payload; reviewers submit verdicts one at a time over days.
  `ReviewDecision` rows accumulate and are replayed as a single `Command(resume=...)`.

## Build phases

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Skeleton: config, DB, API stubs, pass-through nodes, checkpointer, persist/resume test | in progress |
| 2 | Ingestion + hybrid retrieval (dense + BM25, RRF) | |
| 3 | `threshold` baseline classifier, end-to-end matrix (JSON + CSV) | |
| 4 | `cross_encoder` classifier, confidence gate, retry loop | |
| 5 | Human review: `interrupt()`, review endpoints, resume | |
| 6 | Optional HF Inference Providers LLM backend | |

## Limitations

- **Scanned PDFs are not supported.** An `OCRBackend` protocol is defined with a
  `NotImplemented` default so one can be dropped in later.
- Single-node only. The SQLite checkpointer does not scale past one process; a
  multi-instance deployment would need the Postgres saver.
- Auth is a single static API key. There is no user system, and none is planned —
  it is out of scope.
- No frontend, no LMS integration, no multi-tenancy, no cloud deployment.
