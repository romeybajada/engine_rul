"""Was the gate's block of cap 140 more than luck? (D-14) Diary Entry 2, the blocked change.

Loads the models of the tracked linux/amd64 training runs for caps 125 and 140 at seeds 3217, 1 and 2 (rul-train
--seed --rul-cap), from MLflow, and scores each on the frozen FD001 test files at each engine's last flight:
  per run     RMSE, PHM, late share, RMSE where true RUL <= 50, and the error on the 11 engines above the 125 cap
  paired      PHM(140) - PHM(125) for the same seed, over 2,000 redraws of the 100 test engines: both models scored
              on the same engines in each draw, so the engines' own difficulty cancels out
The metrics are rul-gate's own (engine_rul.gate), so this table and the CI gate cannot disagree.

Run on linux/amd64 after the six training runs.   python scripts/change_check.py -> reports/change_check.json
"""
import json
import os
import platform
from pathlib import Path

import mlflow
import numpy as np
from mlflow import MlflowClient

from engine_rul.config import load_config
from engine_rul.data import holdout_sha256
from engine_rul.gate import holdout_metrics, holdout_predictions
from engine_rul.model import load_bundle
from engine_rul.tracking import git_state

N_BOOT = 2000
SEEDS = [3217, 1, 2]
CAPS = [125, 140]


def latest_run(client, experiment_id, seed, cap):
    """The newest clean linux/amd64 training run for this seed and cap."""
    runs = client.search_runs([experiment_id], f"params.seed = '{seed}' and params.rul_cap = '{cap}' "
                              "and tags.machine = 'x86_64' and tags.git_dirty = 'false'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    if not runs:
        raise SystemExit(f"no clean x86_64 training run for seed {seed}, cap {cap}: run rul-train --seed {seed} --rul-cap {cap}")
    return runs[0]


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")


def main():
    config = load_config()
    danger = config["gate"]["late_danger_cycles"]
    uri = os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(config["mlflow"]["experiment"])

    preds, rows = {}, []
    for cap in CAPS:
        for seed in SEEDS:
            run = latest_run(client, exp.experiment_id, seed, cap)
            logged = Path(mlflow.artifacts.download_artifacts(run.data.tags["model_uri"])) / "artifacts"
            bundle = load_bundle(next(logged.glob("*.joblib")))         # named after MODEL_PATH at training time
            pred, true = holdout_predictions(bundle, config)
            preds[(cap, seed)] = pred
            e = pred - true
            above = true > 125                                   # the 11 test engines the change was meant to reach
            m = holdout_metrics(pred, true, danger)
            rows.append({"cap": cap, "seed": seed, "mlflow run": run.info.run_id, "git commit": run.data.tags["git_commit"],
                         "rmse": round(m["rmse"], 3), "phm": round(m["phm"], 1), "late share": m["late_share"],
                         "engines > 40 late": m["late_over_danger"], "gate passed": m["phm"] <= config["gate"]["phm_max"],
                         "rmse, true RUL <= 50": round(rmse(e[true <= 50]), 2), "engines with true RUL <= 50": int((true <= 50).sum()),
                         "rmse, 11 engines above 125": round(rmse(e[above]), 2), "mean error, 11 engines above 125": round(float(e[above].mean()), 2),
                         "rmse, the other 89": round(rmse(e[~above]), 2), "engines above 125": int(above.sum())})

    rng = np.random.default_rng(config["seed"])
    idx = rng.integers(0, len(true), size=(N_BOOT, len(true)))           # the same redraws for every seed
    paired = {}
    for seed in SEEDS:
        d = np.array([holdout_metrics(preds[(140, seed)][i], true[i], danger)["phm"]
                      - holdout_metrics(preds[(125, seed)][i], true[i], danger)["phm"] for i in idx])
        point = holdout_metrics(preds[(140, seed)], true, danger)["phm"] - holdout_metrics(preds[(125, seed)], true, danger)["phm"]
        paired[seed] = {"phm difference (140 - 125)": round(point, 1),
                        "95% interval": [round(float(np.percentile(d, q)), 1) for q in (2.5, 97.5)],
                        "share of redraws where 140 is worse": round(float((d > 0).mean()), 3)}

    commit, dirty = git_state()
    report = {"holdout": "FD001 test files, last flight of each of 100 engines", "bootstrap draws": N_BOOT,
              "machine": platform.machine(), "holdout sha256": holdout_sha256(config["holdout_files"]),
              "git commit": commit, "git dirty": dirty, "runs": rows, "paired, same seed": paired}
    if uri.lower() != "none":
        mlflow.set_experiment(config["mlflow"]["experiment"])
        with mlflow.start_run(run_name="change-check") as run:
            mlflow.log_params({"n_boot": N_BOOT, "seeds": ",".join(map(str, SEEDS)), "caps": ",".join(map(str, CAPS))})
            for r in rows:
                mlflow.log_metrics({f"cap{r['cap']}_seed{r['seed']}_phm": r["phm"],
                                    f"cap{r['cap']}_seed{r['seed']}_rmse_above125": r["rmse, 11 engines above 125"]})
            for seed, p in paired.items():
                mlflow.log_metrics({f"paired_dphm_seed{seed}": p["phm difference (140 - 125)"],
                                    f"paired_dphm_seed{seed}_lo": p["95% interval"][0], f"paired_dphm_seed{seed}_hi": p["95% interval"][1]})
            mlflow.set_tags({"git_commit": commit, "git_dirty": dirty, "purpose": "change_check (D-14)",
                             "holdout_sha256": report["holdout sha256"], "machine": report["machine"]})
            mlflow.log_dict(report, "change_check.json")
            report["mlflow run"] = run.info.run_id
    Path("reports").mkdir(exist_ok=True)
    Path("reports/change_check.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
