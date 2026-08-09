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

Phase 5 of 6 — human review works end to end (see [Walkthrough](#walkthrough)).
Phase 4 cross-encoder code is complete but no locally-available checkpoint passes.
See [Choosing a cross-encoder](#choosing-a-cross-encoder),
[the baseline number](#the-baseline-number).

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

## Walkthrough

Verified end to end against a running server. Every response below is real output.

```bash
uv run python scripts/seed_demo.py
```

```bash
uv run uvicorn chorus.api.main:app
```

Set `K="X-API-Key: dev-local-key"` and `B=http://127.0.0.1:8000`, then:

**1. Create a course**

```bash
curl -s -X POST $B/courses -H "$K" -H "Content-Type: application/json" -d '{"code":"CS3011","title":"Database Systems"}'
```

**2. Upload the three documents** (repeat per file; `year` applies to papers)

```bash
curl -s -X POST $B/courses/$CID/documents -H "$K" -F "file=@data/samples/paper_2025.txt" -F "doc_type=paper" -F "year=2025"
```

**3. Start a run** — returns `202` immediately with a `run_id`; work happens in the background

```bash
curl -s -X POST $B/runs -H "$K" -H "Content-Type: application/json" -d "{\"course_id\":\"$CID\"}"
```

**4. Poll until it pauses**

```bash
curl -s $B/runs/$RID -H "$K"
```

`{"status":"awaiting_review", ...}`

**5. See what needs a human**, with the evidence to decide it

```bash
curl -s $B/runs/$RID/review -H "$K"
```

```
outstanding: 3
  OBJ003  Understand normalization         papers=['2']
  OBJ004  Apply normalization              papers=['2']
  OBJ011  Diagnose concurrency anomalies   papers=['5']
```

**6. Submit a verdict**

```bash
curl -s -X POST $B/runs/$RID/review/OBJ011 -H "$K" -H "Content-Type: application/json" -d '{"verdict":"tested_not_taught","note":"Q5 assesses it; materials state week 10 not delivered"}'
```

**7. Resume** — every recorded verdict is replayed as one payload

```bash
curl -s -X POST $B/runs/$RID/resume -H "$K"
```

**8. Get the matrix**

```bash
curl -s $B/runs/$RID/matrix -H "$K"
```

```
summary: {'taught_and_tested': 8, 'unresolved': 2, 'tested_not_taught': 1}
  -> OBJ011  Diagnose concurrency anomalies  tested_not_taught  human_override=True
```

**9. Or as CSV**

```bash
curl -s $B/runs/$RID/matrix.csv -H "$K"
```

The run pauses across a process restart: the service can be stopped between steps 5
and 6 and the reviewer can come back days later.

### A confidently wrong verdict is invisible to review

Worth stating plainly, because it shapes what the review gate can and cannot save you
from. The gate surfaces *low-confidence* items. In the walkthrough above, the planted
objective "Describe transaction isolation levels" **never appeared in the queue** —
the `threshold` backend had already marked it `taught_and_tested` at confidence
1.000, so no human was ever asked. Only "Diagnose concurrency anomalies", the other
half of the same outcome, came up for review.

So human review is a safety net for uncertainty, not for overconfidence. A backend
that is confidently wrong produces an *unauditable* matrix, which is a stronger
argument for getting the classifier right than accuracy alone: a wrong-but-flagged
verdict costs a reviewer a minute, while a wrong-but-confident one ships.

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
| 1 | Skeleton: config, DB, API stubs, pass-through nodes, checkpointer, persist/resume test | done |
| 2 | Ingestion + hybrid retrieval (dense + BM25, RRF) | done |
| 3 | `threshold` baseline classifier, end-to-end matrix (JSON + CSV) | done - 6/10, CRITICAL NO |
| 4 | `cross_encoder` classifier, confidence gate, retry loop | code done; blocked on a working checkpoint |
| 5 | Human review: `interrupt()`, review endpoints, resume | done |
| 6 | Optional HF Inference Providers LLM backend | |

## What retrieval can and cannot do

Measured on the sample fixtures with the real `bge-base` embedder. This is the
empirical case for keeping classification as a separate stage, so it is recorded
rather than assumed.

Retrieval **finds** the right evidence. For CLO5 (transaction isolation) the top
paper hit is Q5, the question that assesses it. For CLO4 (indexing) it is Q6.

Retrieval **cannot decide**, in two specific ways:

**1. Scores do not separate.** For CLO2 (normalization) the paper candidates score
0.977 (Q4, ER diagrams — irrelevant), 0.976 (Q1, relational algebra — irrelevant) and
0.976 (Q3, the normalization question in disguise — correct). The right answer ranks
*third*, half a percent behind a question about entity-relationship diagrams. No
threshold placed on that distribution separates signal from noise.

**2. The top hit always scores ~1.0.** RRF fuses on rank, so whatever ranks first
normalises to 1.0 whether or not it is actually relevant. For CLO5 — which is
demonstrably *never taught* — the top material hit is "Week 9: Revision" at 1.000.
Retrieval always returns something, and always returns it confidently.

Together these mean `tested_not_taught` **cannot** be detected from retrieval scores.
The Phase 3 `threshold` baseline is therefore expected to over-report coverage, and
that failure is the number Phase 4 has to beat.

## The baseline number

Phase 3 ships the `threshold` backend: retrieval score only, no model. It exists to
be measured against, and it is measured rather than assumed:

```bash
uv run python scripts/benchmark.py threshold
```

Result on the sample fixtures, with the real `bge-base` embedder:

```
summary: {'taught_and_tested': 8, 'unresolved': 3}
accuracy: 6/10
CRITICAL - planted tested_not_taught detected: NO
```

**It detects zero `tested_not_taught`.** The planted case — CLO5, examined by Q5,
never taught, with the materials stating outright that the topic was not delivered —
comes back `taught_and_tested` at confidence **1.000**. The baseline is maximally
confident about precisely the thing it gets most wrong.

That is not a bug in the implementation; it follows from what the backend can see.
RRF ranks rather than measures, so the top hit normalises to ~1.0 whether or not it
is relevant, and a backend that reads only that score will accept it. Reading the
*text* is the only way to notice that "Week 9: Revision" does not teach transaction
isolation.

Note also the accuracy figure is the *less* interesting number. A backend that marked
everything `taught_and_tested` would score 8/10 here while finding nothing. Phase 4
has to beat 6/10 **and** flip the CRITICAL line to YES; the second is the one that
matters.

## Choosing a cross-encoder

Phase 4 produced a finding worth more than the phase's nominal deliverable: **the
choice of cross-encoder checkpoint decides whether this system works at all**, and
the obvious default is wrong.

```bash
uv run python scripts/compare_cross_encoders.py <model-name>
```

Scores for `cross-encoder/ms-marco-MiniLM-L-6-v2` on the decisive pairs:

| Expected | Score | Pair |
| --- | ---: | --- |
| cover | **-11.22** | Apply normalization ← Q2 (explicit decomposition question) |
| cover | **-11.43** | Apply normalization ← Q3 (no shared vocabulary) |
| reject | -11.42 | Apply normalization ← Q5 (different topic) |
| reject | -11.41 | Apply normalization ← Week 7, Indexing |

The pairs it must accept and the pairs it must reject are **indistinguishable**. It
is a web-search reranker — trained on terse query → *answer passage* — and an exam
question is not an answer passage, it is another question. Against a short curriculum
label it saturates at its floor.

Measured end to end: **0/10, CRITICAL: NO**, against a 6/10 no-model baseline. It is
worse than using no model at all. Tuning the threshold to -2.7 (the only cut that
separates Q5 from the Week 9 trap in isolation) gives 1/10 in the full pipeline,
because retrieval returns eight chunks per corpus and one borderline chunk flips the
verdict.

Two things were ruled out before blaming the checkpoint:

- **Prompt phrasing.** Four query templates were tried (`scripts/compare_cross_encoders.py`
  and the `query_template` argument). All four left the margin between -5.6 and -8.5.
  Not a phrasing problem.
- **Threshold placement.** No single threshold separates the classes, which is what
  "margin is negative" means.

Note *how* it fails. It gets Q5 right (+0.44) for the transaction-isolation
objective — but Q5 shares vocabulary with its objective. It fails on exactly Q2 and
Q3, which do not. It is performing lexical matching with extra steps, which is the
one thing this stage exists to move beyond.

### A second checkpoint, and the same wall

`cross-encoder/stsb-TinyBERT-L-4` (55MB, semantic similarity rather than search
relevance) does markedly better on the hard case: Q3 — the question with **no shared
vocabulary** — scores 0.283, above both irrelevant pairs (0.189, 0.066). It genuinely
bridges the vocabulary gap that ms-marco could not.

It fails on one case, and it is instructive which. The Week 9 trap scores **0.478**,
higher than every legitimate positive. That chunk reads:

> *transaction isolation and concurrency control were scheduled for Week 10 but were
> not delivered this session*

Deciding it does **not** teach transaction isolation requires reading the negation. A
similarity model measures topical overlap, and topically that text is *about*
transaction isolation. No threshold can both accept Q2/Q3 (0.217, 0.283) and reject
it (0.478), so:

| accept | margin scale | accuracy | CRITICAL |
| --- | --- | --- | --- |
| 0.49 | 14 | 0/10 | NO |
| 0.20 | 14 | **8/10** | NO |

The 8/10 is the trap the baseline section warns about: it is achieved by marking
**everything** `taught_and_tested`, finding nothing. Higher accuracy than the 6/10
baseline, and strictly less useful.

This suggests the remaining gap is not a similarity problem at all. Distinguishing
"covers this topic" from "says this topic was skipped" is reading comprehension —
which is what the Phase 6 LLM backend is for.

### The third checkpoint, and what it actually reveals

`BAAI/bge-reranker-base` (1.1GB) eventually downloaded, and its numbers change the
diagnosis. Grouped by objective:

| Objective | should-cover scores | should-reject scores |
| --- | --- | --- |
| Apply normalization | 0.0005, 0.0001, 0.0012 | 0.0000, 0.0000 |
| Transaction isolation | 0.4015 | 0.0635, 0.0000 |
| Evaluate index structures | 0.0044 | 0.0001 |

**Within every objective, the covers outrank the rejects.** The model is not confused
about relevance — including on Q3, the no-shared-vocabulary case, and including the
Week 9 negation trap, which it correctly ranks below Q5.

What fails is the *absolute* scale, which varies by roughly 300× across objectives
(0.0012 for normalization against 0.4015 for isolation). A single global threshold
must sit either above every normalization positive or below the isolation trap, and
there is no value that does both.

So the earlier conclusion — "these models cannot do the task" — was too broad and is
corrected here. The accurate statement is narrower: **the model ranks correctly, and
the global-threshold decision rule cannot use that ranking.**

That points at a fix in *this* codebase rather than a different checkpoint: decide
per objective and relative to that objective's own score distribution, instead of
against one global constant. It is a real design change with a real hazard — a purely
relative rule always promotes *some* candidate, which is exactly the failure mode that
makes RRF scores useless for detecting absence (see
[What retrieval can and cannot do](#what-retrieval-can-and-cannot-do)) — so it needs
its own measured phase rather than being slipped in. It is the recommended next step.

### Recommendation

Until that lands, **`threshold` remains the better of the working backends.**
`BAAI/bge-reranker-base` is the checkpoint to build the per-objective rule on, since
its ranking is already correct on every case in the fixture.

Note the download is heavily throttled without credentials — it stalled repeatedly at
the LFS CDN while the HF API answered in under a second. Set `HF_TOKEN` first.

Verify any candidate before trusting it:

```bash
uv run python scripts/compare_cross_encoders.py <model-name>
```

and remember to retune `CHORUS_CROSS_ENCODER_MARGIN_SCALE` with the model — a scale
suited to logit-range outputs is off by ~20x for a 0..1 model, and the symptom is
every objective coming back `unresolved`.

## Limitations

- **Scanned PDFs are not supported.** An `OCRBackend` protocol is defined with a
  `NotImplemented` default so one can be dropped in later.
- **BM25 is inert on very small corpora.** `rank_bm25`'s Okapi IDF is
  `log((N-n+0.5)/(n+0.5))`, so a term appearing in exactly half of a two-document
  corpus scores `log(1) = 0`, and every score comes out zero. A course with one
  material document and one paper silently degrades to dense-only retrieval. Graceful,
  but a known property rather than a surprise — `test_bm25_is_inert_on_a_tiny_corpus`
  pins it.
- Single-node only. The SQLite checkpointer does not scale past one process; a
  multi-instance deployment would need the Postgres saver.
- Auth is a single static API key. There is no user system, and none is planned —
  it is out of scope.
- No frontend, no LMS integration, no multi-tenancy, no cloud deployment.
