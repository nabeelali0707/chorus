# Sample fixtures

Three hand-written documents for a fictional `CS3011 Database Systems`. Small enough
to read in a minute, and constructed so that two specific cases are present — those
two are what actually demonstrate the system works, as opposed to merely running.

## Planted case 1 — `tested_not_taught`

**CLO5** ("Describe transaction isolation levels and diagnose concurrency anomalies")
is examined by **Q5**, which asks about `READ COMMITTED` and names a concurrency
anomaly.

It is never taught. `materials.txt` covers weeks 1–9 and states outright that
transaction isolation *"was scheduled for Week 10 but was not delivered this
session."*

This is the verdict a department would act on, so it is the one the pipeline must get
right. Any run over these fixtures that does not flag CLO5 as `tested_not_taught` is
broken, regardless of what else it reports.

## Planted case 2 — assessment without shared vocabulary

**CLO2** ("Understand and apply normalization to design schemas free of update
anomalies") is assessed by **Q2** and **Q3**.

Neither question contains the word *normalization*, and **Q3** avoids the technical
register entirely — no "normal form", no "functional dependency", not even
"decompose". It describes a supplier/part table, asks what breaks when a supplier
relocates, and asks the student to restructure the design. A human marker recognises
this instantly as a normalization question. Cosine similarity does not.

This is the pair that separates the Phase 3 baseline from the Phase 4 cross-encoder.
The `threshold` backend is expected to **miss** Q3; the cross-encoder is expected to
**catch** it. If both catch it, the fixture is too easy and should be made harder. If
neither does, the classification stage is not earning its place.

## Control cases

The remaining objectives should come out `taught_and_tested`, so a run that flags
everything is visibly wrong:

| Objective | Taught in | Assessed by |
| --- | --- | --- |
| CLO1 relational model / algebra | Weeks 1–2 | Q1 |
| CLO3 ER modelling | Week 5 | Q4 |
| CLO4 indexing / query cost | Weeks 7–8 | Q6 |

`.txt` rather than `.pdf` on purpose: the fixtures should exercise chunking,
retrieval and classification, not PDF extraction quirks. PDF handling is tested
separately against a generated file.
