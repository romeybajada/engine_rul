"""What the knowledge layer is worth to the notebook's model (Entry 3, task 15; D-23). Diary Entry 3, the ablation.

Notebook cell 24 with the package's own functions (ADR 0001: the same learner and settings; only the inputs change).
Four levels of knowledge, on the same engines:
  A  no context: the raw health sensors
  B  + regime context: the per-regime healthy baseline and the regime id (knowledge 1.0, REGIMES)
  C  + fault-mode context, the notebook's: per fault mode, the mean deviation of the sensors CQ1 returns, each signed
     by its correlation with the cycle over all training engines (knowledge 1.0)
  D  + fault-mode context from knowledge 1.1: the symptoms CQ5 returns, each signed by its stated direction
Fleets: FD004 (six regimes, two fault modes; 248 official test engines, frozen 2027-01-02), the primary comparison;
the frozen FD001 holdout, the secondary one, which can only show that the knowledge does no harm.

Each fleet x condition x seed is one MLflow run, scored at each test engine's last flight. A paired bootstrap over
the test engines (1,000 draws; in each, the difference in RMSE averaged over the seeds) gives each step's 95%
interval. The decision rule, fixed before any run (D-23): a step helps only if the whole interval is below 0.

Only knowledge available at evaluation time: the regime from each flight's settings; the healthy baseline and C's
signs from training engines only; D's directions from FD001 and FD003 training engines (kg/sources.yaml), never from
the fleet scored; the context from each engine's own flights up to now (a rolling mean and a running maximum).

On the official platform, linux/amd64 (ADR 0002), in the dev image with this repository mounted:
    docker build --platform linux/amd64 -f Dockerfile.dev -t engine-rul-dev:amd64 .
    docker run --rm --platform linux/amd64 --network engine-rul_default -v "$PWD":/work -w /work \\
        -e PYTHONPATH=/work/src -e MLFLOW_TRACKING_URI=http://mlflow:5000 engine-rul-dev:amd64 python scripts/kb_ablation.py
The tracking server accepts only the host names in its --allowed-hosts (compose.yaml), so the container joins the
compose network and calls it mlflow.
-> reports/kb_ablation.json
"""
import argparse
import json
import os
import platform
import sys
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from engine_rul.baseline import health_sensors, healthy_baseline, normalise
from engine_rul.config import load_config
from engine_rul.data import SENSORS, assign_regime, holdout_sha256, load_cmapss
from engine_rul.features import WINDOW, features
from engine_rul.kb import PREFIXES, build, fingerprint
from engine_rul.model import lgb_params
from engine_rul.scoring import scores
from engine_rul.tracking import git_state

CONDITIONS = {"A": "no context", "B": "+ regime context", "C": "+ fault-mode context, 1.0 (CQ1, fitted signs)",
              "D": "+ fault-mode context, 1.1 (CQ5 symptoms)"}
STEPS = [("A", "B"), ("B", "C"), ("B", "D"), ("C", "D")]

# Notebook cell 24's query: the health sensors on the component each fault mode affects (CQ1)
CQ1 = """SELECT ?fault ?col WHERE { ?f a cm:FaultMode ; rdfs:label ?fault ; cm:affects ?c .
         ?s a cm:HealthSensor ; cm:observes ?c ; cm:column ?col }"""
# Knowledge 1.1: each fault mode's symptoms and the way they move (CQ5)
CQ5 = """SELECT ?fault ?col ?dir WHERE { ?y a cm:Symptom ; cm:faultMode/rdfs:label ?fault ;
         cm:sensor/cm:column ?col ; cm:direction ?dir }"""


def signed_sensors(kb, Z, fd, tr, health, condition) -> dict:
    """{fault mode: [(sensor, sign)]}. C: CQ1's sensors, signed by their correlation with the cycle in the training
    engines (notebook cell 24). D: CQ5's symptoms, signed by the direction the graph states."""
    found = {}
    if condition == "C":
        sign = {c: np.sign(np.corrcoef(Z.loc[tr, c], fd.loc[tr, "cycle"])[0, 1]) for c in health}
        for fault, col in kb.query(CQ1, initNs=PREFIXES):
            if str(col) in health:
                found.setdefault(str(fault), []).append((str(col), sign[str(col)]))
    else:
        for fault, col, direction in kb.query(CQ5, initNs=PREFIXES):
            if str(col) in health:
                found.setdefault(str(fault), []).append((str(col), 1.0 if str(direction) == "up" else -1.0))
    return found


def context(fd, Z, signed) -> dict:
    """Per flight, each fault mode's signed mean deviation over the engine's last WINDOW flights, and the running
    maximum of the fan-minus-HPC evidence so far. Notebook cell 24."""
    ctx = pd.DataFrame({f: sum(Z[c] * s for c, s in cols) / len(cols) for f, cols in signed.items()}, index=fd.index)
    ctx["fan_vs_hpc"] = ctx["Fan degradation"] - ctx["HPC degradation"]
    ctx_m = ctx.groupby(fd.engine.values, sort=False).rolling(WINDOW, min_periods=1).mean().reset_index(level=0, drop=True)
    return {**{f"ctx · {k}": ctx_m[k].values for k in ctx.columns},
            "ctx · fan evidence so far": ctx_m["fan_vs_hpc"].groupby(fd.engine.values, sort=False).cummax().values}


def feature_sets(fd, tr, health, kb) -> tuple:
    Z = normalise(fd, healthy_baseline(fd[tr], health))
    XB = features(fd, Z).assign(regime=fd.regime.values)
    signed = {k: signed_sensors(kb, Z, fd, tr, health, k) for k in ("C", "D")}
    X = {"A": features(fd, fd[health].astype(float)), "B": XB,
         **{k: XB.assign(**context(fd, Z, signed[k])) for k in ("C", "D")}}
    return X, {k: {f: [(c, int(s)) for c, s in v] for f, v in signed[k].items()} for k in signed}


def rmse_rows(pred, y):
    """RMSE over the last axis: pred (..., engines)."""
    return np.sqrt(np.mean((pred - y) ** 2, axis=-1))


def paired_bootstrap(pred, y, a, b, n_boot, seed) -> dict:
    """RMSE(b) - RMSE(a) on the same redrawn engines, averaged over the seeds; pred[k] is (seeds, engines)."""
    boot = np.random.default_rng(seed).integers(0, len(y), (n_boot, len(y)))
    d = (rmse_rows(pred[b][:, boot], y[boot]) - rmse_rows(pred[a][:, boot], y[boot])).mean(axis=0)
    lo, hi = np.percentile(d, [2.5, 97.5])
    verdict = "helps" if hi < 0 else "harms" if lo > 0 else "no evidence either way"
    return {"step": f"{a} -> {b}", "delta RMSE": round(float(d.mean()), 2), "95% interval": [round(float(lo), 2),
            round(float(hi), 2)], "verdict": verdict}


def run_fleet(cm, fleet, health, kb, tags, config, tracking) -> dict:
    fd = cm[cm.subset == fleet]
    tr, te = (fd.part == "train").values, (fd.part == "test").values
    last = (fd.groupby("engine").cycle.transform("max") == fd.cycle).values[te]
    y = np.minimum(fd.rul.values, config["rul_cap"])
    y_last = fd.rul.values[te][last]
    X, signed = feature_sets(fd, tr, health, kb)
    seeds = config["kb_ablation"]["seeds"]
    pred = {k: np.zeros((len(seeds), len(y_last))) for k in X}
    rows = []
    for k in X:
        for i, seed in enumerate(seeds):
            params = lgb_params({**config, "seed": seed})
            pred[k][i] = lgb.LGBMRegressor(**params).fit(X[k][tr], y[tr]).predict(X[k][te])[last]
            s = scores(pred[k][i], y_last, CONDITIONS[k])
            row = {"condition": k, "seed": seed, "features": X[k].shape[1], "RMSE": round(float(s["RMSE"]), 3),
                   "PHM": round(float(s["PHM score (sum)"]), 1), "late share": round(float(s["late share"]), 3)}
            if tracking:
                with mlflow.start_run(run_name=f"{fleet}-{k}-seed{seed}") as run:
                    mlflow.log_params({"fleet": fleet, "condition": k, "condition_name": CONDITIONS[k], "seed": seed,
                                       "features": X[k].shape[1], "rul_cap": config["rul_cap"], "window": WINDOW,
                                       "baseline_cycles": config["baseline_cycles"],
                                       **{f"lgb_{p}": v for p, v in config["lgb_params"].items()}})
                    mlflow.log_metrics({"rmse": s["RMSE"], "phm": s["PHM score (sum)"], "late_share": s["late share"]})
                    mlflow.set_tags({**tags[fleet], "purpose": "kb_ablation (task 15, D-23)"})
                    row["mlflow run"] = run.info.run_id
            rows.append(row)
            print(f"{fleet} {k} seed {seed:>4}: {X[k].shape[1]:>3} features  RMSE {row['RMSE']:6.2f}  PHM {row['PHM']:9.1f}")
    runs = pd.DataFrame(rows)
    mean = runs.groupby("condition")[["RMSE", "PHM", "late share"]].mean().round(2)
    steps = [paired_bootstrap(pred, y_last, a, b, config["kb_ablation"]["n_boot"], config["seed"]) for a, b in STEPS]
    return {"test engines": int(len(y_last)), "mean over seeds": mean.to_dict(orient="index"), "steps": steps,
            "runs": rows, "signed sensors": signed}


def main(argv=None):
    parser = argparse.ArgumentParser(description="The knowledge ablation: A, B, C, D on FD004 and FD001.")
    parser.add_argument("--fleet", choices=["FD004", "FD001"], action="append", help="default: both")
    args = parser.parse_args(argv)
    config = load_config()
    fleets = args.fleet or ["FD004", "FD001"]
    frozen = {"FD004": (config["kb_holdout_files"], config["kb_holdout_sha256"]),
              "FD001": (config["holdout_files"], config["holdout_sha256"])}
    shas = {fleet: holdout_sha256(frozen[fleet][0]) for fleet in fleets}
    for fleet, sha in shas.items():
        if sha != frozen[fleet][1]:
            sys.exit(f"Refused: {fleet}'s frozen test files have changed (sha256 {sha[:16]}).")
    commit, dirty = git_state()
    uri = os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    tracking = uri.lower() != "none"
    if tracking and dirty != "false":
        sys.exit("Refused: tracked files differ from the commit, so the runs could not be traced to it. Commit first.")
    if tracking:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(config["kb_ablation"]["experiment"])

    cm = load_cmapss()
    cm["regime"] = assign_regime(cm)
    fd1 = cm[cm.subset == config["train_set"]]
    health = health_sensors(fd1[(fd1.part == "train").values], SENSORS)   # the notebook's HEALTH, from FD001
    kb = build(cm)
    kg = fingerprint(cm)
    common = {"git_commit": commit, "git_dirty": dirty, **kg, "machine": platform.machine(),
              "version_lightgbm": lgb.__version__}
    tags = {fleet: {**common, "test_files_sha256": shas[fleet]} for fleet in fleets}

    report = {"settings": {"seeds": config["kb_ablation"]["seeds"], "n_boot": config["kb_ablation"]["n_boot"],
                           "rul_cap": config["rul_cap"], "window": WINDOW, "lgb_params": config["lgb_params"],
                           "health sensors": health, "decision rule": "a step helps only if its whole 95% interval is below 0"},
              **common, "conditions": CONDITIONS}
    for fleet in fleets:
        report[fleet] = {"test files sha256": shas[fleet], **run_fleet(cm, fleet, health, kb, tags, config, tracking)}
        for s in report[fleet]["steps"]:
            print(f"{fleet} {s['step']}: {s['delta RMSE']:+.2f} {s['95% interval']}  {s['verdict']}")
    Path("reports").mkdir(exist_ok=True)
    Path("reports/kb_ablation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
