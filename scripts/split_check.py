"""Random split against the split by engine (D-11). Diary Entry 2, the splits table.

Same features, same model, same FD001 training engines: only the way rows are dealt into five folds changes.
Random rows (the notebook's Trap 1) puts neighbouring flights of one engine on both sides; by engine cannot.
Each split is recorded as an MLflow run; the third row of the table, the frozen FD001 test files, is the
last rul-train run (models/last_run_id).

python scripts/split_check.py -> reports/split_check.json
"""
import json
import os
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
from sklearn.model_selection import KFold

from engine_rul.baseline import health_sensors, healthy_baseline, normalise
from engine_rul.config import load_config
from engine_rul.data import SENSORS, assign_regime, holdout_sha256, load_cmapss
from engine_rul.features import features
from engine_rul.model import engine_folds, lgb_params
from engine_rul.tracking import LAST_RUN, git_state


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def cross_validate(X, y, folds, config, same_prev, same_next):
    """Out-of-fold predictions, and for each row whether a neighbouring flight of the same engine (cycle ± 1)
    was in its training folds. same_prev / same_next: row i - 1 / i + 1 is the same engine."""
    oof = np.zeros(len(y))
    neighbour = np.zeros(len(y), bool)
    for a, b in folds:
        oof[b] = lgb.LGBMRegressor(**lgb_params(config)).fit(X.iloc[a], y[a]).predict(X.iloc[b])
        in_train = np.zeros(len(y), bool)
        in_train[a] = True
        neighbour[b] = ((same_prev[b] & in_train[np.maximum(b - 1, 0)])
                        | (same_next[b] & in_train[np.minimum(b + 1, len(y) - 1)]))
    return oof, neighbour


def main():
    config = load_config()
    np.random.seed(config["seed"])
    cm = load_cmapss()
    cm["regime"] = assign_regime(cm)
    fd1 = cm[(cm.subset == config["train_set"]) & (cm.part == "train")].reset_index(drop=True)
    health = health_sensors(fd1, SENSORS)
    X = features(fd1, normalise(fd1, healthy_baseline(fd1, health)))
    y = np.minimum(fd1.rul.values, config["rul_cap"])
    zone = fd1.rul.values <= 50
    # row i's neighbours are rows i ± 1 only when they belong to the same engine
    same_prev = np.r_[False, fd1.engine.values[1:] == fd1.engine.values[:-1]]
    same_next = np.r_[fd1.engine.values[:-1] == fd1.engine.values[1:], False]

    splits = {
        "random_rows": KFold(config["n_folds"], shuffle=True, random_state=config["seed"]).split(X),
        "by_engine": engine_folds(X, y, fd1.engine.values, config["n_folds"], config["seed"]),
    }
    uri = os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    tracking = uri.lower() != "none"
    if tracking:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(config["mlflow"]["experiment"])
    commit, dirty = git_state()

    table = []
    for name, folds in splits.items():
        oof, neighbour = cross_validate(X, y, folds, config, same_prev, same_next)
        row = {
            "split": name,
            "OOF RMSE (capped, all cycles)": round(rmse(oof, y), 2),
            "OOF RMSE (true RUL <= 50)": round(rmse(oof[zone], fd1.rul.values[zone]), 2),
            "held-out flights with a neighbour in training": round(float(neighbour.mean()), 3),
        }
        if tracking:
            with mlflow.start_run(run_name=f"split-{name}") as run:
                mlflow.log_params({"split": name, "seed": config["seed"], "n_folds": config["n_folds"],
                                   "rul_cap": config["rul_cap"], "window": config["window"]})
                mlflow.log_metrics({"oof_rmse": row["OOF RMSE (capped, all cycles)"],
                                    "oof_rmse_last50": row["OOF RMSE (true RUL <= 50)"],
                                    "neighbour_in_train": row["held-out flights with a neighbour in training"]})
                mlflow.set_tags({"git_commit": commit, "git_dirty": dirty, "purpose": "split_check (D-11)",
                                 "train_data_sha256": holdout_sha256([f"CMaps/train_{config['train_set']}.txt"]),
                                 "holdout_sha256": config["holdout_sha256"]})
                row["mlflow run"] = run.info.run_id
        table.append(row)

    holdout = None
    if tracking and Path(LAST_RUN).exists():
        run = mlflow.get_run(Path(LAST_RUN).read_text().strip())
        holdout = {"split": "frozen FD001 test files (last flight of 100 unseen engines)",
                   "RMSE": round(run.data.metrics["holdout_rmse"], 2), "PHM score": round(run.data.metrics["holdout_phm"], 1),
                   "late share": run.data.metrics["holdout_late_share"], "mlflow run": run.info.run_id,
                   "git_dirty": run.data.tags.get("git_dirty")}
    report = {"cross-validation on the 100 FD001 training engines": table, "holdout (rul-train)": holdout,
              "git commit": commit, "git dirty": dirty}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/split_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
