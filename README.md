# engine-rul

Remaining useful life (RUL) of turbofan engines, from NASA's C-MAPSS simulation (Task 22, ARI3217).
The model is the one given in `notebooks/22_turbofan_rul.ipynb`.

- **Data:** Kaggle `behrad3d/nasa-cmaps`, CC0. Simulated engines, no personal data.
- **Training fleet:** FD001 (one regime, one fault mode). **Frozen holdout:** the official FD001 test files, SHA-256 `5c2b2cf46966…`.
- **Target:** RUL capped at 125 cycles. **Window:** 30 cycles. Cost and capacity assumptions: `config/config.yaml`.

## Install

Python 3.12. From this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
make install
```

## Run

```bash
rul-fetch               # downloads the whole dataset once into data/raw/cmapss (run this first)
rul-validate            # data contract on the raw files: exit 0 if valid
rul-train               # trains, scores the FD001 test files, writes models/model.joblib and reports/train_metrics.json
python scripts/data_check.py   # the counts behind the diary's data-check table -> reports/data_check.json
make test               # unit tests (the service tests that need the model skip until rul-train has run)
make serve              # POST /rul on http://localhost:8000 (docs at /docs)
```

`DATA_DIR` in the environment overrides where the data lives (default `data/`).

## Serve

`POST /rul` is stateless (D-04 Option A): the client sends the engine's last flights, the service keeps no history.

- **Request:** `engine_id` and `flights`, 1–30 rows of `cycle`, `setting1..3`, `s1..s21`.
  - Cycles must be in order, with no gaps or repeats.
  - At cycle *c*, the request must hold the last min(30, *c*) flights. The rolling features count rows, not cycles.
  - Values must be finite numbers, with no unknown fields.
- **Response:** `rul` (in cycles, capped at 125 in training), the `cycle` it refers to, and `model_version` (the first 12 hex digits of the bundle's SHA-256).
- **422** is returned for an incomplete window, or for a flight regime that the training fleet never flew (for example FD002's).
- **Window vs full history:** the features agree to within 1e-14, but that rounding can flip a near-tied tree split.
  - On the FD001 test rows, 1.3% of predictions differ, by at most 1.6 cycles.
  - The official score moves from 12.9262 to 12.9256 RMSE, inside ADR 0002's gate.

## Container

The image trains the model while it is built, on the official platform (ADR 0002), and then serves it.

```bash
rul-fetch                                              # the build copies data/raw, so fetch first
docker build --platform linux/amd64 -t engine-rul:0.1 .
docker run -d --name rul-api --platform linux/amd64 -p 8000:8000 engine-rul:0.1
docker run --rm --platform linux/amd64 engine-rul:0.1 cat reports/train_metrics.json   # the official numbers
python scripts/skew_test.py                            # container vs package on the same rows -> reports/skew_test.json
```

- **Training inside the build:** test RMSE 13.165872, PHM 238.0455 on x86_64. This matches ADR 0002's reference and passes its gate.
- **Image size:** 1.1 GB on disk, 260 MB compressed.
  - Python libraries: 647 MB (pyarrow 170, scipy 139, pandas 81, scikit-learn 49, numpy 70).
  - Raw data: 45 MB.
  - Model: 0.85 MB.
- **Build time:** 95 s on an Apple M3 under x86 emulation, including 9.5 s of training.
- **Skew test:** it sends 494 windows (100 FD001 test engines) to the container and compares with the package's own prediction inside the same image.
  - Result: 0 mismatches, max difference 0.0.
  - A planted float32 conversion in the serving path gives 75 mismatches (max 1.65 cycles), so the test fails.

## Prediction log

Every prediction is stored in PostgreSQL (D-06). Postgres runs in its own container, and the log lives in a named volume.

```bash
cp env.example .env          # then set DB_PASSWORD
docker compose up -d --build
docker compose exec db psql -U rul -d rul -c "select * from predictions order by id desc limit 5"
```

- **Columns:** `created_at`, `engine_id`, `cycle`, `rul` and `model_version`.
- **Rejected requests (422) are not logged.**
- **If the database is down, predictions are still returned**, and the failure is written to the API's log.

## Monitoring

`docker compose up -d --build` also starts Prometheus (scraping `GET /metrics` every 5 s) and Grafana on
http://localhost:3000, with the "Engine RUL Service" dashboard. This is the Session 4 stack, reused from the Gozo Channel exercise.

```bash
python3 monitoring/replay.py --fleet FD001     # the model's own fleet: 0% outside regime 0
python3 monitoring/replay.py --fleet FD002     # six regimes: the envelope panel jumps to ~85%
```

| Metric | What it is |
|---|---|
| `rul_requests_total{status}` | requests by HTTP status, including those rejected by validation |
| `rul_request_latency_seconds` | latency histogram, for p50 and p95 |
| `rul_input_flights_total{regime}` | regime of each request's newest flight, counted before the regime check (D-07) |

## Knowledge layer

The notebook's tables (sensors, components, regimes, fault modes) built into an RDF graph with a version of its
own, checked in `make ci` (ADR 0004). Release 1.0: 288 triples, store sha256 `9657e23305a0bc76`. Release 1.1 adds
each fault mode's symptom directions (ADR 0005): 334 triples, store sha256 `9360196d44a15127`.

```bash
make kg-check       # build from nothing, build again (same sha256), answer the five competency questions
make kg-validate    # the store against the SHACL shapes in kg/shapes.ttl
make kg-count       # instances per class, the release and the sha256
make kg-release     # tag kg-vX.Y on a clean commit, the store's sha256 in the tag's message
```

| File | What it holds |
|---|---|
| `kg/schema.yaml` | the classes and relationships, with cardinalities, and the version |
| `kg/questions.yaml` | the competency questions in SPARQL, each with its expected answer and how it was worked out |
| `kg/shapes.ttl` | what every resource must have |
| `kg/sources.yaml` | where each fact came from, with the SHA-256 of each source file |

The facts stay in `src/engine_rul/data.py` and `kb.py`, where the model reads them, so the model and the graph
cannot disagree. A change to them is a change to the knowledge: raise the version in `kg/schema.yaml`. Every MLflow
training run is tagged with `kg_version` and `kg_sha256`, the release its features' tables belong to.

**What the knowledge is worth (task 15, ADR 0005):** `scripts/kb_ablation.py` trains the notebook's model with four
levels of knowledge on FD004's 248 frozen test engines, three seeds, on linux/amd64 (command in its docstring). Regime
knowledge: −4.07 RMSE (95% interval −5.30 to −2.89). Fault-mode knowledge as the notebook built it: +0.27 (−0.36 to
+0.96); from release 1.1's symptom directions: −0.46 (−0.82 to −0.10). Runs: `docs/mlflow/kb_ablation_runs.csv`.

### What the data must meet, and what enforces it

| Condition | Enforced by | In `make ci` |
|---|---|---|
| 26 columns, integer unit and cycle ≥ 1, no missing values, throttle angle 60 or 100 | data contract, `rul-validate` (pandera) | yes |
| each engine's cycles start at 1 and step by 1; one RUL line per test engine, none negative | data contract, `rul-validate` | yes |
| the frozen holdout is unchanged (SHA-256 `5c2b2cf46966…`) | `rul-validate` | yes |
| a sensor is one column, with one symbol and one unit, and exactly one of health, regime or control | shapes | yes |
| a health sensor observes at least one component; a regime or control sensor observes none | shapes | yes |
| a fault mode affects one component, and some health sensor observes that component | shapes | yes |
| a regime has one altitude (0–42 kft), Mach number (0–0.84) and throttle angle (60 or 100) | shapes | yes |
| a fleet flies at least one regime, carries at least one fault mode, and has train and test engines | shapes | yes |
| every resource names a source | shapes | yes |
| a symptom has one fault mode, one health sensor, one direction and a source; its sensor observes the component the fault mode affects; no fault mode both raises and lowers a sensor | shapes | yes |
| each symptom moves its way in at least 90% of its fault mode's training engines, and none is left out | test, against the data files | yes |
| the regimes stated for each fleet are the ones its flights fall in | test, against the data files | yes |
| regime and control sensors are constant within every regime, health sensors are not | test, against the data files | yes |
| the engine counts are the files' (the readme swaps FD004's) | test, against the data files | yes |
| every source file is the one recorded in `kg/sources.yaml` | test | yes |
| a request's flights are in one of the training fleet's regimes | `POST /rul` refuses it (422) | at serving time |
| a sensor's links to components are physically right | nobody yet: engineering review, task E1 | **no** |
| a test engine's fault mode | not in the data (only each fleet's) | **no** |
| which FD003 engines have the fan fault (the fan directions rest on it) | an inference: the engines that do not move as FD001's do | **no** |

The shapes catch malformed knowledge. They cannot catch a well-formed wrong link: a health sensor linked to the wrong
component passes every check above, and so does CQ1's expected answer, which was written from the same table.
Release 1.1 showed it twice (ADR 0005): T50 listed as an HPC symptom failed the shapes, but T50 linked to the HPC as
well, with the expected answers updated to match, passed everything.

## Results (Apple M3, arm64)

| | Notebook (build machine) | This package |
|---|---|---|
| Test RMSE (last cycle, 100 engines) | 13.2 | 12.9 |
| Test PHM score (sum) | 238 | 226 |
| OOF RMSE (capped, all cycles) | 12.3 | 12.3 |
| Training time (OOF + final fit) | — | 6.5 s |
