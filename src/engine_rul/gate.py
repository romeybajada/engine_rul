"""rul-gate: the quality gate (D-13, ADR 0003). Scores the trained bundle on the frozen FD001 test files and fails
(exit 1) if the holdout changed, the model breaks a rule in config.yaml's `gate`, or, on linux/amd64, its score is
not the reference model's (ADR 0002). CI runs it after rul-train."""
import json
import logging
import os
import platform
import sys
from pathlib import Path

import numpy as np

from engine_rul.baseline import normalise
from engine_rul.config import load_config
from engine_rul.data import assign_regime, holdout_sha256, load_cmapss
from engine_rul.features import features
from engine_rul.model import load_bundle
from engine_rul.scoring import phm_score

logger = logging.getLogger(__name__)

REPORT = "reports/gate.json"


def holdout_predictions(bundle, config):
    """The bundle's prediction and the true RUL at the last flight of each test engine (notebook Section 3)."""
    cm = load_cmapss()
    cm["regime"] = assign_regime(cm)
    test = cm[(cm.subset == config["train_set"]) & (cm.part == "test")]
    last = (test.groupby("engine").cycle.transform("max") == test.cycle).values
    X = features(test, normalise(test, bundle["baseline"]))[bundle["feature_names"]]
    return bundle["model"].predict(X)[last], test.rul.values[last]


def holdout_metrics(pred, true, danger):
    """The gate's metrics. scripts/gate_check.py bootstraps these same functions, so the two cannot disagree."""
    e = np.asarray(pred) - np.asarray(true)
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "phm": float(phm_score(e).sum()),
            "late_share": float((e > 0).mean()), "late_over_danger": int((e > danger).sum())}


def check(m, gate):
    """Every rule the model breaks, as readable reasons; empty means it passes."""
    failures = []
    if m["phm"] > gate["phm_max"]:
        failures.append(f"PHM {m['phm']:.1f} > {gate['phm_max']} (the gate metric)")
    if m["late_over_danger"] > gate["late_over_danger_max"]:
        failures.append(f"{m['late_over_danger']} engine(s) more than {gate['late_danger_cycles']} cycles late "
                        f"> {gate['late_over_danger_max']} (safety floor)")
    if m["rmse"] > gate["rmse_max"]:
        failures.append(f"RMSE {m['rmse']:.2f} > {gate['rmse_max']} (sanity check: no better than no model)")
    return failures


def reproduces(m, repro, official):
    """Differences from ADR 0002's reference beyond the band: the gate band on the official platform, the info band elsewhere."""
    band = repro["gate_band"] if official else repro["info_band"]
    return [f"{k.upper()} {m[k]:.4f} is {m[k] - repro['reference'][k]:+.4f} from the reference {repro['reference'][k]} (band ±{band[k]})"
            for k in ("rmse", "phm") if abs(m[k] - repro["reference"][k]) > band[k]]


def main():
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config()
    gate = config["gate"]
    sha = holdout_sha256(config["holdout_files"])
    if sha != config["holdout_sha256"]:
        logger.error("REFUSED: the frozen holdout has changed (SHA-256 %s…, expected %s…); nothing was scored",
                     sha[:12], config["holdout_sha256"][:12])
        sys.exit(1)
    pred, true = holdout_predictions(load_bundle(os.environ.get("MODEL_PATH", config["model_path"])), config)
    m = holdout_metrics(pred, true, gate["late_danger_cycles"])
    failures = check(m, gate)
    official = platform.machine() in ("x86_64", "AMD64")
    drift = reproduces(m, config["reproduction"], official)
    if official:
        failures += [f"not the reference model: {d}" for d in drift]
    else:
        logger.warning("Running on %s: the thresholds are set for linux/amd64 (ADR 0002), so this result is only indicative",
                       platform.machine())
        for d in drift:
            logger.warning("Outside the cross-platform band: %s", d)
    Path(REPORT).parent.mkdir(parents=True, exist_ok=True)
    Path(REPORT).write_text(json.dumps({"metrics": m, "gate": gate, "failures": failures, "passed": not failures,
                                        "machine": platform.machine(), "holdout sha256": sha}, indent=2))
    logger.info("PHM %.1f (max %s) · engines > %d late: %d (max %d) · RMSE %.2f (max %s)", m["phm"], gate["phm_max"],
                gate["late_danger_cycles"], m["late_over_danger"], gate["late_over_danger_max"], m["rmse"], gate["rmse_max"])
    if failures:
        for f in failures:
            logger.error("GATE FAILED: %s", f)
        sys.exit(1)
    logger.info("Gate passed")


if __name__ == "__main__":
    main()
