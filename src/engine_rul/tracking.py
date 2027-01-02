"""Record a training run in MLflow (Session 6, D-12): parameters, metrics, code version, data fingerprints and the model."""
import logging
import subprocess
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.pyfunc import PythonModel

logger = logging.getLogger(__name__)

LAST_RUN = "models/last_run_id"

# MLflow metric names allow no brackets or commas, so the report's names are mapped to short ones
METRICS = {
    "test RMSE": "holdout_rmse",
    "test PHM score (sum)": "holdout_phm",
    "test late share": "holdout_late_share",
    "OOF RMSE (capped, all cycles)": "oof_rmse",
    "OOF RMSE (true RUL <= 50)": "oof_rmse_last50",
    "train seconds (OOF + final fit)": "train_seconds",
}


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def git_state():
    """The commit the code came from, and whether tracked files differ from it. A run from a dirty tree
    cannot be rebuilt from its commit, so it is recorded as such (Session 6)."""
    try:
        return git("rev-parse", "HEAD"), str(bool(git("status", "--porcelain", "--untracked-files=no"))).lower()
    except (OSError, subprocess.CalledProcessError):
        return "unknown", "unknown"      # outside a git repository, for example inside an image


def knowledge_state():
    """The knowledge release the run's features belong to (Entry 3, task 16). The features read REGIMES and
    SENSOR_TABLE, and the graph is built from the same tables, so a run records which release it saw. Outside the
    repository (the image has no kg/), unknown."""
    try:
        from engine_rul.kb import fingerprint
        return fingerprint()
    except (OSError, KeyError):
        return {"kg_version": "unknown", "kg_sha256": "unknown"}


class RulBundle(PythonModel):
    """The whole bundle, not the bare LightGBM: without the per-regime baseline and the column order,
    a registered model could not rebuild the features it was trained on (the skew test's lesson)."""

    def load_context(self, context):
        from engine_rul.model import load_bundle
        self.bundle = load_bundle(context.artifacts["bundle"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        """One engine's last flights in, the RUL at the last flight out: the same path as POST /rul."""
        from engine_rul.service import predict_window
        return [predict_window(self.bundle, model_input)]


def log_run(config, report, model_path, example):
    """Log one finished training run; returns its run ID."""
    commit, dirty = git_state()
    with mlflow.start_run() as run:
        mlflow.log_params({
            "seed": config["seed"],
            "train_set": config["train_set"],
            "rul_cap": config["rul_cap"],
            "window": config["window"],
            "baseline_cycles": config["baseline_cycles"],
            "n_folds": config["n_folds"],
            **{f"lgb_{k}": v for k, v in config["lgb_params"].items()},
        })
        mlflow.log_metrics({short: report[name] for name, short in METRICS.items()})
        mlflow.set_tags({
            "git_commit": commit,
            "git_dirty": dirty,
            "train_data_sha256": report["train data sha256"],
            "holdout_sha256": report["holdout sha256"],
            "holdout_unchanged": str(report["holdout unchanged"]).lower(),
            "gate_passed": str(report["gate passed"]).lower(),         # the registry registers only passing runs (D-13)
            "gate_phm_max": config["gate"]["phm_max"],
            "machine": report["machine"],
            **knowledge_state(),
            **{f"version_{k}": v for k, v in report["versions"].items()},
        })
        mlflow.log_dict(report, "train_metrics.json")
        logged = mlflow.pyfunc.log_model(name="model", python_model=RulBundle(),
                                         artifacts={"bundle": str(model_path)}, input_example=example)
        mlflow.set_tag("model_uri", logged.model_uri)
    Path(LAST_RUN).parent.mkdir(parents=True, exist_ok=True)
    Path(LAST_RUN).write_text(run.info.run_id)
    logger.info("Run %s recorded in MLflow (commit %s, dirty %s)", run.info.run_id, commit[:7], dirty)
    return run.info.run_id
