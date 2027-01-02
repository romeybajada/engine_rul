"""Export the MLflow runs and the registry to files in the repository (D-12, D-15). Diary Entry 2.

The tracking server runs locally, so a reader of the repository cannot open a run ID. This writes every run of the
experiment, with its parameters, headline metrics and tags, and every registered version with its aliases, so each
run ID quoted in the diary can be checked against its commit, machine and fingerprints.

It also copies the git-ignored reports of the Entry 2 follow-ups (REPORTS), which name their own commit, machine and
MLflow run. The gate and split checks are rows of runs.csv. Entry 3: the knowledge ablation's experiment (task 15,
D-23) as kb_ablation_runs.csv, and its report.

python scripts/export_runs.py -> docs/mlflow/runs.csv, kb_ablation_runs.csv, registry.json, docs/mlflow/reports/
"""
import json
import os
import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from engine_rul.config import load_config

OUT = Path("docs/mlflow")
REPORTS = ["change_check.json", "drift_check.json", "drift_check_FD003.json", "kb_ablation.json"]
COLUMNS = ["run_id", "tags.mlflow.runName", "start_time", "tags.git_commit", "tags.git_dirty", "tags.machine",
           "params.seed", "params.rul_cap", "metrics.holdout_rmse", "metrics.holdout_phm", "metrics.holdout_late_share",
           "metrics.oof_rmse", "metrics.oof_rmse_last50", "metrics.neighbour_in_train", "tags.gate_passed", "tags.purpose",
           "metrics.model_phm", "metrics.model_phm_lo", "metrics.model_phm_hi", "metrics.model_rmse", "metrics.model_rmse_lo",
           "metrics.model_rmse_hi", "metrics.baseline_phm", "metrics.baseline_rmse", "metrics.model_late_over_danger",
           "tags.train_data_sha256", "tags.holdout_sha256"]
KB_COLUMNS = ["run_id", "tags.mlflow.runName", "start_time", "tags.git_commit", "tags.git_dirty", "tags.machine",
              "params.fleet", "params.condition", "params.seed", "params.features", "metrics.rmse", "metrics.phm",
              "metrics.late_share", "tags.kg_version", "tags.kg_sha256", "tags.test_files_sha256"]


def main():
    config = load_config()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"]))
    runs = mlflow.search_runs(experiment_names=[config["mlflow"]["experiment"]], order_by=["attributes.start_time ASC"])
    OUT.mkdir(parents=True, exist_ok=True)
    runs[[c for c in COLUMNS if c in runs.columns]].to_csv(OUT / "runs.csv", index=False)
    kb = mlflow.search_runs(experiment_names=[config["kb_ablation"]["experiment"]], order_by=["attributes.start_time ASC"])
    kb[[c for c in KB_COLUMNS if c in kb.columns]].to_csv(OUT / "kb_ablation_runs.csv", index=False)

    client = MlflowClient()
    name = config["mlflow"]["model_name"]
    model = client.get_registered_model(name)
    versions = sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version))
    registry = {"model": name, "aliases": model.aliases,
                "versions": [{"version": int(v.version), "run_id": v.run_id, "tags": v.tags, "description": (v.description or "")[:200]}
                             for v in versions]}
    (OUT / "registry.json").write_text(json.dumps(registry, indent=2))
    (OUT / "reports").mkdir(exist_ok=True)
    for report in REPORTS:
        shutil.copy(Path("reports") / report, OUT / "reports" / report)
    print(f"{len(runs)} runs, {len(kb)} ablation runs, {len(versions)} versions, aliases {model.aliases} -> {OUT}/")


if __name__ == "__main__":
    main()
