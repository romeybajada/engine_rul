"""Which metric should gate the model? (D-13) Diary Entry 2, the gate table.

Scores the trained bundle and the no-model baseline ("every engine lives the fleet average", notebook Section 3)
on the frozen FD001 test files, at each engine's last flight, and gives each metric a 95% bootstrap interval:
the 100 test engines are redrawn with replacement 2,000 times. "late_over_danger" counts engines predicted more
than 40 cycles late: listed at T = 50, reviewed every 10 cycles, such an engine can fail before the next review.
The metrics are rul-gate's own (engine_rul.gate), so this table and the CI gate cannot disagree.

Run after rul-train.   python scripts/gate_check.py -> reports/gate_check.json
"""
import json
import os
import platform
from pathlib import Path

import mlflow
import numpy as np

from engine_rul.config import load_config
from engine_rul.data import holdout_sha256, load_cmapss
from engine_rul.gate import holdout_metrics, holdout_predictions
from engine_rul.model import load_bundle
from engine_rul.tracking import git_state

N_BOOT = 2000


def bootstrap(pred, true, rng, danger):
    """95% interval of each metric over N_BOOT redraws of the test engines (the same redraws for every model)."""
    idx = rng.integers(0, len(true), size=(N_BOOT, len(true)))
    draws = [holdout_metrics(pred[i], true[i], danger) for i in idx]
    return {k: [float(np.percentile([d[k] for d in draws], q)) for q in (2.5, 97.5)] for k in draws[0]}


def main():
    config = load_config()
    danger = config["gate"]["late_danger_cycles"]
    pred, true = holdout_predictions(load_bundle(os.environ.get("MODEL_PATH", config["model_path"])), config)
    cm = load_cmapss()
    fd1 = cm[cm.subset == config["train_set"]]
    test = fd1[fd1.part == "test"]
    last_cycle = test.groupby("engine").cycle.max().values           # engines in the same order as holdout_predictions
    mean_life = fd1[fd1.part == "train"].groupby("engine").cycle.max().mean()
    preds = {
        "LightGBM (given model)": pred,
        "fleet-average life (no model)": np.clip(mean_life - last_cycle, 0, config["rul_cap"]),
    }

    table = {}
    for name, pred in preds.items():
        rng = np.random.default_rng(config["seed"])          # same engine redraws for both models
        point, ci = holdout_metrics(pred, true, danger), bootstrap(pred, true, rng, danger)
        table[name] = {k: {"value": round(point[k], 3), "95% interval": [round(x, 3) for x in ci[k]],
                           "interval width / value": round((ci[k][1] - ci[k][0]) / point[k], 2) if point[k] else None}
                       for k in point}
    commit, dirty = git_state()
    report = {"holdout": "FD001 test files, last flight of each of 100 engines", "bootstrap draws": N_BOOT,
              "machine": platform.machine(), "holdout sha256": holdout_sha256(config["holdout_files"]),
              "git commit": commit, "git dirty": dirty, "metrics": table}

    uri = os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    if uri.lower() != "none":
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(config["mlflow"]["experiment"])
        with mlflow.start_run(run_name="gate-check") as run:
            mlflow.log_params({"n_boot": N_BOOT, "danger_cycles": danger, "seed": config["seed"]})
            for name, short in [("LightGBM (given model)", "model"), ("fleet-average life (no model)", "baseline")]:
                for k, v in table[name].items():
                    mlflow.log_metrics({f"{short}_{k}": v["value"], f"{short}_{k}_lo": v["95% interval"][0],
                                        f"{short}_{k}_hi": v["95% interval"][1]})
            mlflow.set_tags({"git_commit": commit, "git_dirty": dirty, "purpose": "gate_check (D-13)",
                             "holdout_sha256": report["holdout sha256"], "machine": report["machine"]})
            report["mlflow run"] = run.info.run_id
    Path("reports").mkdir(exist_ok=True)
    Path("reports/gate_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
