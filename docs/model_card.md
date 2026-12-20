# Model card: engine_rul version 1

| | |
|---|---|
| Model | `engine_rul`, version 1, alias `champion` |
| What it predicts | How many more flights a turbofan engine can make before it fails (its remaining useful life, RUL) |
| Algorithm | LightGBM regression on rolling sensor features, seed 3217 |
| Trained from | Run `6604d5bad8d94fb693f3755791a1458a`, commit `a788527`, on linux/amd64 |
| Owner | Romey Bajada (the provider) |
| Deployer | The airline's CAMO |
| Card written | 15-12-2026; revised 20-12-2026 after a peer review |

## Intended use

**Who uses it, and for what.** Planners in the airline's CAMO, the organisation that manages
its engines' airworthiness. Every week they review the fleet and fill up to 4 extra hangar
slots. The model predicts how many flights each engine has left before it fails, and the
weekly list shows every engine it predicts at 50 flights or fewer, lowest first. A prediction
of 30 means that engines whose sensors looked like this one's usually had about 30 flights
left, give or take about 13. It is an estimate, not a promise for one engine.

**A tool, not a replacement.** The model only sees 21 sensors and 3 flight settings over the
last 30 flights. It knows nothing about an engine's maintenance history, inspection findings
or recent repairs, and the planner and certifying staff do. The model helps decide *which*
engine goes into the hangar first. Whether an engine is fit to fly is always decided by
certifying staff.

**What it saves against a fixed schedule.** Without a model, the simplest plan removes every engine at a fixed
age. In a simulation of the 100 training engines, removing each at 150 flights cost about €118.5k per engine;
the model's weekly list cost €38.7k, with 2 failures in service per 100 engines. On fresh simulated calendars,
that is about €7.0M saved per 100 engines (€5.5M to €9.3M). This compares against a fixed age, not against an
airline's real maintenance programme, which the data does not include.

**When more engines are due than there are slots.** The list normally has about 8 engines due a week, and there
are 4 extra slots. The planner fills them lowest prediction first, the rule every result in this card assumes,
and may swap an engine for a reason from its maintenance history, recording why. Engines without a slot stay
on next week's list. If one of them is predicted at 10 flights or fewer, it could fail before the next review,
so the planner escalates it to the CAMO planning lead, who decides on an extra slot.

**Classification: not high-risk, as intended.** Under the EU AI Act, an aviation product's AI is high-risk only
if it is a safety component (Article 6(1), Annex I Section B). This model is not one: it ranks engines for
extra hangar slots on top of the approved maintenance programme, and mandatory inspections, life limits and
certifying staff still catch an engine it misses. Maintenance planning is not an Annex III use either.

**It must not be used for:**

- **Replacing or relaxing required maintenance.** That covers mandatory inspections such as
  the borescope, life-limited parts and airworthiness directives. If the model replaced any of
  these, it would become a safety component, high-risk under the EU AI Act, and the CAMO would
  become its provider (Article 25).
- **Engines flying in conditions it has never seen.** It learned from engines in one set of
  flight conditions. The service refuses other conditions with an error (HTTP 422) rather than
  guessing.
- **A go / no-go decision for a single engine.**

## Data

| | Training | Holdout |
|---|---|---|
| Files | `train_FD001.txt` | `test_FD001.txt` and `RUL_FD001.txt` |
| Engines | 100 engines run until they failed (20,631 flights) | 100 other engines, stopped part-way through their life, with their true remaining life in a separate file |
| SHA-256 | `963b5e22825b...` (full value: `train_data_sha256` tag on the run) | `5c2b2cf469669e043e972de397538f97783753fddf6777265102a2ee61260563` |
| Frozen | | 15 November 2026, commit `2472162` |

**Where the data comes from.** NASA's C-MAPSS simulator (Saxena and Goebel, 2008),
downloaded from Kaggle (`behrad3d/nasa-cmaps`, licence CC0). The engines are **simulated**.
No real aircraft, airline or person is in the data.

**What the data covers.** One set of flight conditions and one way of wearing out (the
high-pressure compressor). Real engines fly in many conditions and fail in many ways.

**What the data lacks.** There are no dates, only flight numbers, so we assume 10 flights
make one week. There is no maintenance history, and no sensor faults or differences between
operators. Seven of the 21 sensors never change in this dataset, so the model ignores them.

**Known errors in the documentation.** The dataset's readme says there are 26 sensors, but
there are 21. It also swaps the engine counts of one of the other datasets (FD004). The
paper that defines the score prints its two constants the wrong way round. We follow its
Figure 9, where late predictions cost more than early ones.

**Labels arrive late, and not always.** The true remaining life of an engine is only known
once it fails. In the holdout it comes from a separate file. In service, a good plan takes
engines into the hangar **before** they fail, so their true life is rarely seen. Any data
collected for retraining will therefore be missing the engines the model handled well.

**Checking the data.** To check that a copy of the holdout is the frozen one, run
`rul-validate`. It recomputes the SHA-256 of the two holdout files and stops if it differs
from the value in `config/config.yaml`.

## Metrics

Scored once on the frozen holdout, at the last flight of each of the 100 test engines, on
linux/amd64. The intervals come from redrawing the 100 engines 2,000 times.

| Metric | Model (95 % interval) | No model: predict the fleet's average life | Gate |
|---|---|---|---|
| PHM score (gate metric) | 238 (172 to 315) | 23,170 | 325 or less |
| Engines predicted more than 40 flights late | 0 (the worst was 30.8 late) | 12 | none |
| RMSE, in flights | 13.17 (11.1 to 15.2) | 36.8 | 30 or less |
| Share of predictions that are late | 59 % (49 to 68 %) | 54 % | not gated |

**Why the PHM score is the gate.** A late prediction says an engine has more life than it
really has. That is the dangerous mistake, because it can leave an engine off the list until
it fails in service, at about €300k. An early prediction only wastes some life, at about
€1.5k a flight. The PHM score punishes late predictions much more than early ones, and RMSE
treats them the same. If every prediction drifted 5 flights late, RMSE would only rise from
13.17 to 14.28, well within its own noise, but the PHM score would rise from 238 to 325.

**Where the threshold came from.** The list is reviewed every 10 flights. The threshold of
325 is this model drifting 5 flights late, half a review interval. It was set from the
planning rule, not from the score, and it sits just above the top of today's interval (315),
so an equally good retrain does not fail by bad luck. Retrains with other seeds scored 235 to
239.

**The 40-flight safety floor.** An engine predicted at 51 is not listed. If it really has 10
flights or fewer, it fails before the next review. So any engine predicted more than 40
flights late fails the gate on its own.

**Do not trust a random split.** If the flights are shuffled before they are split, the
RMSE comes out at 6.18, twice too optimistic. Neighbouring flights of the same engine end up
on both sides, and they are almost identical. Split by engine, the honest figure is 12.33.

## Limitations

- **It cannot tell how young an engine is.** Early in life, an engine's sensors look healthy
  whether it has 150 or 300 flights left. The model was therefore trained to say "125 or more"
  for any healthy engine. The 11 test engines with more than 125 flights left have an RMSE of
  21.95, against 11.63 for the other 89.
- **It may lean late.** 59 % of its predictions are late, the more dangerous direction. But the
  95 % interval (49 to 68 %) includes 50 %, and predicting the fleet's average life gives 54 %,
  so the data cannot yet tell a lean from luck. The 50-flight listing rule and the gate guard
  against late predictions either way, and nobody should read a single prediction as exact.
- **One set of conditions, one way of failing.** On a fleet that flies in six sets of
  conditions (FD002), the frozen model's RMSE is 46.8, and its weekly list goes quiet while
  engines fail. A new way of wearing out under the same conditions (FD003) does not set off the
  conditions alert; Alert 2 under Monitoring caught it first.
- **Simulated engines.** Real engines have maintenance history, sensor faults and
  differences between operators that the simulator does not have.
- **A small holdout.** With 100 test engines, the gate can just tell a 5-flight late drift
  from luck. Anything smaller goes unnoticed.

## Monitoring

**What to watch, and when to act.** All alerts go to the engineer on call and the CAMO planning lead.
"Young engines" are those in their first 40 flights, whose sensors should look healthy.

| Alert | Trigger | Normal weeks | Action |
|---|---|---|---|
| 1. Unfamiliar flight conditions | More than 5 % of a week's flights from conditions the model never saw | 0 % | Two weeks running: retrain, step 1. The service also refuses these flights (HTTP 422) |
| 2. Young engines' health shifts | PSI of `s3_mean`, the top input feature, on young engines above 1.0, two weeks running | 0.43 or less (2.62 once, in the fleet's launch week, hence two weeks) | Borescope the flagged engines; their findings are the first labels for step 2 |
| 3. The list goes quiet | Fewer than 2 engines due, two weeks running, while the fleet is flying | 5 or more once the fleet has matured (median 8) | Investigate: the model may be failing silently, by asking for nothing |
| Backstop | PSI of the predictions on young engines above 1.0 | 0.28 or less | Investigate |

Alert 3 is the last line: in the FD002 replay below it fires in week 41, three weeks before the first failure and ten
weeks after Alert 1. The replay's fleet started all at once, so its normal weeks are not a steady fleet's;
re-set the threshold from the real fleet's first months.

**Why not watch the model's error?** The true life of an engine is only known once it fails,
weeks or months later. In a replay where a six-condition fleet (FD002) joined the FD001
fleet, the model's error was at its best while 43 % of flights came from unfamiliar
conditions, because the only engines it could be scored on were old FD001 ones. The
conditions alert fired 13 weeks before the first new engine failed
(`docs/monitoring/drift.png`). When a fleet with a new way of wearing out (FD003) joined instead, Alert 1 never
fired and failures rose from 2 to 11 per 100 engines. Alert 2 fired in week 35, 20 weeks before the first
failure (`docs/monitoring/drift_FD003.png`). Its rule was set after seeing FD003, so it still needs testing on
another shift.

**Retraining.** Step 1 needs no labels. Build a healthy baseline for each new set of flight
conditions from the new engines' first flights. In the replay, this cut the new fleet's
failures from 99 to 10 per 100 engines (€298k to €61k per engine). Step 2 is a full retrain, once enough failures and shop findings
from the new fleet have arrived. Both go through the gate and the registry like any other
model.

## Rollback

**Who may move the champion alias.** The ML engineer proposes a new champion, and only runs
that passed the gate, came from committed code and were trained on linux/amd64 can be
registered. A candidate must also beat the champion on a paired test over the same holdout engines, because
the gate's threshold alone let a worse model through. The CAMO planning lead approves a promotion. The engineer on call may roll back
without approval, because a rollback returns to a version that was already approved.

**Which version is which.** Every registered version passed the gate and was trained on linux/amd64, so
any of them is safe to go back to. `rul-registry show` prints this table, and each version carries its hash in
MLflow as the tag `bundle_hash`.

| Version | MLflow run | Seed | PHM | Bundle hash (`GET /health`) | Where it is |
|---|---|---|---|---|---|
| 1 (champion) | `6604d5ba` | 3217 | 238.0 | `02b993c116cf` | Built into the image `engine-rul:0.1`: what production serves |
| 2 | `b6ce53a2` | 1 | 238.8 | `9d35e81d8dab` | Registry only: `rul-registry fetch 2` |
| 3 | `10d2b508` | 2 | 235.5 | `343e034d7f4b` | Registry only: `rul-registry fetch 3` |

**How to roll back production.** The API serves the model built into its Docker image, not the registry's
champion, so moving the alias alone changes nothing in production. From the project folder, with the virtual
environment active and MLflow running, to go back to version 2:

```bash
rul-registry fetch 2                                        # copies version 2's bundle to rollback/model.joblib and checks its hash
MODEL_PATH=rollback/model.joblib docker compose up -d api   # restarts the API on that bundle
curl -s localhost:8000/health                               # model_version must be 9d35e81d8dab, from the table
rul-registry alias champion 2                               # only now: record the rollback in the registry
```

If `model_version` is not the hash in the table, production is still serving the old model: do not move the
alias, and call the ML engineer. To return to the image's own model (version 1), run `docker compose up -d api`
without `MODEL_PATH`; `/health` then reports `02b993c116cf`. Versions never change; only the alias moves.

**Tested** on 20-12-2026: version 1 → 2 → 1, and `/health` reported `02b993c116cf`, `9d35e81d8dab`, then
`02b993c116cf`.
