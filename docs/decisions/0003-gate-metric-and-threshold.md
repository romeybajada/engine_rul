# ADR 0003: Gate on the PHM score (≤ 325), with a 40-cycles-late safety floor and an RMSE sanity check

**Status:** accepted · **Date:** 2026-12-13 · **Entry:** 2, Session 05 · **Decision log:** D-11, D-13

## Context
`make ci` must fail when the model is not good enough to plan hangar inductions. The gate scores the trained model
on the frozen FD001 test files (SHA-256 `5c2b2cf46966…`, frozen in `2472162`), at the last flight of each of the
100 test engines, on the official platform `linux/amd64` (ADR 0002). The task card (C4) asks for a gate on RMSE and
the PHM score; the diary brief asks for one metric, chosen against a baseline with a bootstrap interval.

**What the plan can tolerate.** At each weekly review an engine is listed when its predicted RUL is ≤ 50, and reviews
are 10 cycles apart. An engine predicted 51 is not listed; if its true RUL is ≤ 10 it fails before the next review.
So a prediction **more than 40 cycles late** can cause an in-service failure (€300k), while an early one wastes life
(€1.5k a cycle). Direction matters: one failure costs as much as 200 wasted cycles.

**Candidates** (`scripts/gate_check.py`, 2,000 bootstrap redraws of the 100 test engines, `linux/amd64`):

| Metric | Given model | 95% interval | No-model baseline (fleet-average life) |
|---|---|---|---|
| RMSE (cycles) | 13.17 | 11.13 – 15.15 | 36.79 (30.35 – 42.80) |
| PHM score (sum) | 238 | 171.9 – 315.4 | 23,170 (4,391 – 54,987) |
| Late share | 59% | 49% – 68% | 54% |
| Engines > 40 cycles late | 0 (worst: 30.8 late) | 0 – 0 | 12 (6 – 19) |

**What each metric catches.** Every prediction shifted, to imitate a model drifting optimistic (late) or
pessimistic (early):

| Shift (cycles) | −10 | −5 | 0 | +3 | +5 | +6 | +8 | +10 |
|---|---|---|---|---|---|---|---|---|
| RMSE | 16.18 | 13.88 | 13.17 | 13.63 | 14.28 | 14.70 | 15.70 | 16.87 |
| PHM | 321 | 241 | 238 | 279 | 325 | 355 | 428 | 522 |
| Engines > 40 late | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |

PHM's interval is about twice as wide as RMSE's relative to its value (0.58 against 0.30): a few late engines
dominate an exponential sum. But PHM moves further than its own noise when the model drifts late: at +5, PHM rises
36% (87 points against a half-width of ~72), RMSE 8% (1.1 cycles against ~2.0). RMSE would let a 5-cycle optimistic
drift through. For early drift the two are about even relative to their noise.

## Decision
The gate fails if any of these holds (`rul-gate`, thresholds in `config/config.yaml` → `gate`):

1. **The holdout changed:** its SHA-256 differs from the frozen value. Nothing is scored.
2. **Gate metric: PHM > 325.** 325 is today's model drifting **5 cycles late**: half a review interval of optimism,
   an eighth of the 40-cycle margin. It is set from the plan, not from the score, and it sits just above the top
   of today's 95% interval (315), so an equally good retrain does not fail by luck.
3. **Safety floor: any engine more than 40 cycles late.** Taken directly from the plan above.
4. **Sanity check: RMSE > 30.** Kept because the task card asks for RMSE and a manager reads cycles. 30 is below the
   no-model baseline's luckiest bootstrap draw (30.35). It catches a broken model, not a drift; PHM fires first.

5. **Reproduction (ADR 0002): on `linux/amd64`, a score more than ±0.01 RMSE or ±0.5 PHM from the reference
   (13.1659 / 238.05).** Rules 2–4 ask "is the model good enough?"; this asks "is it the model we think it is?". It
   catches a silent change (for example a library update) that still passes rules 2–4. A deliberate model change
   re-baselines the reference in ADR 0002 and config, in its own commit; the band is never widened. On other
   platforms the ±0.25 / ±13 band only warns.

Each training run is tagged `gate_passed` in MLflow, and only passing runs may be registered (Session 06).

## Consequences
- **Good:** the gate punishes the expensive direction, matches the plan's margin, and refuses a changed holdout.
  The metrics are computed by one function (`engine_rul.gate.holdout_metrics`) for both the gate and the table above.
- **Accepted risk:** the threshold is only 10 points above the interval's top. With 100 test engines the holdout can
  just about tell a 5-cycle late drift from luck; a smaller drift is invisible to it. More test engines would sharpen
  the gate.
- **Known limit:** the gate cannot see a shifted fleet (FD002's six regimes). That is monitoring's job (D-07, Entry 2
  drift plan), not the gate's.
- **Honest note:** the threshold was chosen after the model's score was known. The 5-cycle rule comes from the
  review interval; the interval check was done afterwards, and the score was never improved to pass.
- **Platform:** the thresholds hold on `linux/amd64`. On the Mac the same model scores 226 (interval top 296), so a
  local `rul-gate` warns that its result is only indicative.

## Evidence
- **Gate table:** MLflow run `60a99d43ab0644c395fc5471b13a3e99` (linux/amd64, commit `7f5c7b5`); Mac `b949eba91a5044f8b9f0423d827d04ae`.
  Training on linux/amd64: `dcc152bee21c4ce0ad8e1b6c73db21ff`.
- **CI passing** (main, `47d3f95`): https://github.com/romeybajada/engine_rul/actions/runs/49043166782 —
  RMSE 13.1659, PHM 238.0455 on a real x86 CPU, matching the emulated reference to four decimals.
- **CI failing** (branch `raise-rul-cap-140`, `245c07d`, not merged): https://github.com/romeybajada/engine_rul/actions/runs/49043483375 —
  raising `rul_cap` to 140, meant to reach the 11 test engines above 125, gave PHM 327.8 > 325 (RMSE 14.13, 67% late),
  and failed the reproduction check by +89.7 PHM. The quality gate caught it by 2.8 points, the accepted risk above.
- **Correctly let through** (no change to four decimals): `n_jobs` 1/2/4/−1; numpy 2.5.5, scikit-learn 1.10.0, pandas 3.1.2.

## Alternatives rejected
- **RMSE as the gate metric:** symmetric. A model drifting 5 cycles late (the dangerous direction) moves it by
  half its own noise, so it passes.
- **Threshold relative to the baseline** (e.g. RMSE < 36.8): a model three times worse than today would pass.
- **Threshold relative to today's model** (e.g. PHM ≤ the interval's top): circular, since the model sets its own
  bar, and it never asks whether the model is good enough for the hangar.
- **PHM ≤ 355 or 428** (6 or 8 cycles late): safer from false alarms, but it gives away more of the 40-cycle margin
  with no business reason.

## Update, 2026-12-20: the cap 140 block was luck
- **Correction:** the reproduction check (rule 5) fails *every* model change by design, so its +89.7 says nothing
  about quality. Only rules 2–4 judged cap 140, and rule 2 by 2.8 points.
- **Seeds** (`scripts/change_check.py`, run `f00486f4954446afaf7535185a16064b`, `23b3d84`, linux/amd64): cap 140
  scores PHM 327.8 (seed 3217, fail), 325.1 (seed 1, fail by 0.1) and **323.1 (seed 2, pass)**. The seed spread at cap
  125 is 235.5–238.8, so an absolute threshold this close to a candidate's score is a coin toss.
- **Paired test:** cap 140 minus cap 125 at the same seed, over the same 2,000 redraws of the 100 test engines:
  +89.7 (23.2 to 165.7), +86.3 (30.5 to 144.2), +87.6 (17.5 to 160.1). Every interval is above zero: cap 140 is worse,
  whatever the seed.
- **Consequence:** the threshold stays (it answers "good enough for the hangar?"), but a candidate replacing the
  champion must also beat it on the paired test ("better than what we fly?"). To be added to CI for the project.
