# ADR 0004: A small knowledge layer, the notebook's graph as a release, checked in CI

**Status:** accepted · **Date:** 2026-12-29 · **Entry:** 3, Sessions 07–08 · **Decision log:** D-18, D-19, D-20

## Context
The notebook's tables are knowledge: which sensor observes which component (`SENSOR_TABLE`), the six flight regimes
(`REGIMES`), the fault modes of each fleet. Until now they were code constants that nothing checked, and the
notebook's own Section 7 shows what that costs and what the knowledge is worth:

- **A source was wrong.** The dataset's readme states 248 train / 249 test engines for FD004; the files hold 249 /
  248. Nothing in the pipeline read the readme, so nothing noticed.
- **The knowledge carries the drift alert.** Alert 1 (D-16) is "flights outside the training regimes": 0.0% on FD001,
  about 85% on FD002. Which regimes the training fleet flew is a fact about the fleets, not about the model.
- **The ablation (FD004, notebook Section 7).** Regime context is worth **3.8 cycles of RMSE** (95% interval 2.6 to
  5.1; PHM 7,150 → 4,146). Fault-mode context, built naively from the sensor links, adds **+0.2** (−0.4 to +0.9):
  nothing yet. The assistant's retrieval: recall@1 **0.62 → 0.94** with the graph's expansion, on 16 questions
  written with the manual, so an illustration, not a result.
- **The champion does not use it.** It is trained on FD001, one regime and one fault mode.

Four competency questions (`kg/questions.yaml`) say what the layer must answer: the sensors on the component each
fault mode degrades (CQ1), the sensors set by the regime or controller (CQ2), the fleets needing per-regime
normalisation (CQ3), and, mine, the regimes each fleet flies that the training fleet never flew (CQ4, Alert 1).

## Options
1. **No knowledge layer.** Keep the tables as code. Free, and enough for the champion today. Loses: no check that the
   tables agree with the data, no version, no record of where a fact came from; the readme's error stays invisible.
2. **The notebook's graph as a release (chosen).** `build_kb` packaged unchanged; the questions as SPARQL tests; SHACL
   shapes; checks against the data files; a version and a tag with the store's SHA-256; a source for every resource.
3. **A fuller ontology now.** Symptom directions per fault mode, an inferred fault mode per engine, the manual's
   sections linked to components. That is task E1 (and S1), and E1 must first review the sensor links themselves;
   building on links nobody has reviewed would bake them in.

## Decision
Option 2. The facts stay in the package's tables, because ADR 0001 packages the notebook's code unchanged and the
model uses `REGIMES` and `SENSOR_TABLE` directly; the graph is built from those tables and the data files by
`rul-kg`, so the model and the knowledge cannot disagree. The engine counts are counted from the files, not taken
from the readme. The knowledge has its own version (`kg/schema.yaml`, 1.0), separate from the code's. `make ci`
runs `kg-check` (build twice, same SHA-256, every question as expected) and `kg-validate` (the shapes), before
training. A release is `make kg-release`: a tag `kg-v1.0` whose message records the store's fingerprint.

## Consequences
- A change to the knowledge is a change to code (`data.py` or `kb.py`) and goes through a pull request like any
  other. The version in `kg/schema.yaml` must be raised by hand; nothing checks that it was.
- CQ2, CQ3 and CQ4 are checked against the data in every run. **CQ1 is not, and cannot be:** whether T30 observes
  the HPC is engineering knowledge, and the expected answer was written from the same table it tests. That passing
  test shows the graph applies the table faithfully, not that the table is right. Task E1's review is the only check.
- The shapes catch malformed knowledge (a health sensor that observes nothing, a sensor of two kinds, a fault mode no
  sensor can see, a fact with no source). They cannot catch a well-formed wrong link.
- One more artefact to build and check: about one second in `make ci`.
- **Revisit** if E1 shows fault-mode context helps (then option 3), or if the champion is retrained on a six-regime
  fleet (then the regime knowledge enters the model's own inputs, and a wrong regime table would change predictions).
