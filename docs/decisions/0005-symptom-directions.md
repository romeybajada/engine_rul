# ADR 0005: Each fault mode's symptom directions, one symptom per resource, read on the affected component

**Status:** accepted · **Date:** 2027-01-02 · **Entry:** 3, Session 09 · **Decision log:** D-21, D-22 ·
**Knowledge:** 1.0 → 1.1

## Context
Knowledge 1.0 (ADR 0004) says which sensors observe the component each fault mode degrades (CQ1). It does not say
which way they move, so a feature built from it adds sensors that rise to sensors that fall, and they cancel: the
notebook's fault-mode context gave **+0.2** RMSE (−0.4 to +0.9) on FD004. Task E1 begins with each fault mode's
symptom directions.

The directions can be read from the training engines, but not with equal confidence for the two fault modes:

- **HPC:** FD001 has only HPC degradation. Per engine, the last 15 cycles against the first 15: T30, Ps30 and
  htBleed rise in all 100 engines; P30 and phi fall in all 100. Nc (70%) and NRc (57%) move neither way reliably.
- **Fan:** FD003 mixes HPC and fan degradation and does not label its engines. P30 rises in 44 of its 100 training
  engines; the other 56 move exactly as FD001's engines do, so they are taken to be the HPC faults and the 44 the
  fan faults. In those 44, Nf and NRf rise and BPR falls in every engine; P15 rises in about half. **That split is an
  inference, not a label.**
- **T50 rises in every engine of both groups**, and has the strongest correlation with RUL in FD001 (−0.68). The
  graph says it observes the LPT, not the HPC.

## Options
1. **Two properties**, `cm:raises` and `cm:lowers`, from a fault mode to a sensor. About 12 triples. Loses: a link
   cannot carry its own source, so the HPC directions (checked on FD001) and the fan directions (inferred from FD003)
   would look equally sure.
2. **A symptom as a resource (chosen):** fault mode, sensor, direction, source. About 5 times the triples and one
   more class; each symptom names the evidence it rests on.
3. **A table in the code only.** Free; no shapes, no version, no source: option 1 of ADR 0004 again.

## Decision
Option 2. A symptom is a health sensor that **observes the component its fault mode affects** and moves the same way
in **at least 90%** of the fault mode's training engines (`SYMPTOMS` in `kb.py`; 5 HPC, 3 fan). Only training
engines are used. Each symptom's source is `fd001-trends` (HPC, checkable) or `fd003-fan-split` (fan, inferred).

What checks what:

| Condition | Enforced by |
|---|---|
| a symptom has one fault mode, one health sensor, one direction (up or down) and a source | shapes |
| a symptom's sensor observes the component its fault mode affects | shapes (SPARQL) |
| no fault mode both raises and lowers one sensor | shapes (SPARQL) |
| each symptom moves its way in at least 90% of its fault mode's training engines | test, against the data files |
| no sensor on the affected component that moves one way in 90% of engines is left out | test, against the data files |
| the 44 fan engines are the FD003 engines that do not move as FD001's do | test (checks the split, not that it is right) |

CQ5 ("which way does each sensor move under each fault mode?") has an expected answer worked out from the data,
unlike CQ1.

## The faulty change and its correction (task 14)
- **Faulty:** T50 listed as an HPC symptom, with CQ5's expected answer updated to match (`9b421bd`). CQ5 passed,
  because its author wrote the expected answer; the direction test passed, because T50 does rise. The shape rejected
  it: *a symptom's sensor observes the component its fault mode affects.* CI run
  [53306487450](https://github.com/romeybajada/engine_rul/actions/runs/53306487450) stopped at `kg-validate`, after
  `kg-check` had passed.
- **Corrected:** T50 removed (`b21dddc`). CI run
  [53306958723](https://github.com/romeybajada/engine_rul/actions/runs/53306958723) passed; the store was
  `9360196d44a15127` again, as before the faulty change, on linux/amd64 as on the Mac.
- Considered and rejected: adding "T50 observes the HPC" to the sensor table. That passes the shape by changing a
  fact to suit a check, and would silently change CQ1 and the fault-mode features.

## Consequences
- **The rule is stricter than the physics.** HPC wear does heat the gas the LPT sees, so a true downstream effect
  is rejected along with the false one. W31 and W32 fall in every FD001 engine and are left out for the same reason.
  **Next step (E1):** model downstream effects separately, e.g. `cm:downstreamEffect` with the gas-path order Fan →
  LPC → HPC → Burner → HPT → LPT, checked by a shape that the sensor sits after the affected component. Not now: the
  gas-path order would be new knowledge nobody has reviewed (the reason ADR 0004 declined option 3).
- The fan directions are only as good as the FD003 split. If the split is wrong, the test still passes.
- Silence is not "no effect": Nc, NRc and P15 are not symptoms, because they move neither way reliably.
- A well-formed wrong link still passes everything. Tried on 2027-01-02: the rejected correction above (T50 linked
  to the HPC and listed as its symptom, with CQ1 and CQ5's expected answers updated) passes all five questions, the
  shapes (0 violations) and every data test. The only test that failed was the planted fault that uses T50 as its
  example, a test of the shape, not of the knowledge. Only a review of `SENSOR_TABLE` (E1) would notice.
- **Revisit** if more seeds or another fleet move the B → D interval above 0 (the result below would then be luck),
  or if engine-level fault labels become available (then the fan directions become checkable).

## Result (task 15, D-23; 2027-01-02)
`scripts/kb_ablation.py`, linux/amd64, commit `9663c30`, knowledge 1.1; seeds 3217, 1, 2; 1,000 paired draws over the
248 frozen FD004 test engines (`docs/mlflow/kb_ablation_runs.csv`, `docs/mlflow/reports/kb_ablation.json`). At seed
3217, A, B and C reproduce the notebook exactly (29.53, 25.70, 25.95).

| Step on FD004 | ΔRMSE | 95% interval | Verdict (rule fixed before the runs) |
|---|---|---|---|
| A → B, + regime | −4.07 | −5.30 to −2.89 | helps |
| B → C, + fault mode the notebook's way (1.0) | +0.27 | −0.36 to +0.96 | no evidence |
| B → D, + fault mode from the symptoms (1.1) | **−0.46** | **−0.82 to −0.10** | **helps** |
| C → D, 1.0 → 1.1 | −0.73 | −1.50 to −0.13 | helps |

The notebook's context signed P30 and phi **+1** in its HPC score (their correlation with the cycle over all training
engines, pulled by the fan faults); 1.1 states **down**. Signed per fault mode, the same kind of context goes from
nothing to a small gain: under 2% of RMSE, PHM 4,173 → 3,930. D changes both the sensors (CQ5's 8, not CQ1's 11) and
the signs, so the result compares the releases, not the signs alone. On the FD001 holdout no step shows evidence
either way (B → D +0.66, −0.60 to +1.81): the champion's one-fault fleet gains nothing, and it keeps not using it.
