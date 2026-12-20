"""rul-registry: register runs and move aliases in the MLflow model registry (Session 06, D-15).

  rul-registry register [--run-id ID]   register a run (default: the last rul-train run here), only if it passed the
                                        gate, came from committed code and trained on linux/amd64
  rul-registry alias champion 2         point the champion alias at version 2
  rul-registry show                     list versions, their metrics and aliases
  rul-registry card 1                   attach docs/model_card.md to version 1 (its description), once committed
"""
import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from engine_rul.config import load_config
from engine_rul.tracking import LAST_RUN, git

logger = logging.getLogger(__name__)

OFFICIAL = ("x86_64", "AMD64")      # ADR 0002: the gate's thresholds hold on linux/amd64 only


def refusal(tags):
    """Why a run may not become a candidate for production, or None if it may. Only passing runs enter (Session 06)."""
    if tags.get("gate_passed") != "true":
        return "it failed the gate: tracked, but not registered"
    if tags.get("git_dirty") != "false":
        return "it came from uncommitted changes: commit, train again, then register"
    if tags.get("machine") not in OFFICIAL:
        return f"it was trained on {tags.get('machine')}, not linux/amd64, where the model is served (ADR 0002)"
    return None


def register(client, name, run_id=None):
    if run_id is None:
        if not Path(LAST_RUN).exists():
            logger.error("No run recorded here yet: run rul-train first, or pass --run-id")
            return 1
        run_id = Path(LAST_RUN).read_text().strip()
    run = client.get_run(run_id)
    reason = refusal(run.data.tags)
    if reason:
        logger.error("Run %s refused: %s", run_id, reason)
        return 1
    version = mlflow.register_model(run.data.tags["model_uri"], name)
    client.set_model_version_tag(name, version.version, "run_id", run_id)
    logger.info("Registered run %s as %s version %s", run_id, name, version.version)
    return 0


def card_refusal(porcelain):
    """An attached card must be traceable to a commit, like the model it describes."""
    if porcelain:
        return "the card has uncommitted changes: commit it first, so the attached text matches a commit"
    return None


def card_url(commit, path):
    """The card as committed, on GitHub: a link that never changes when the card is edited later."""
    remote = git("remote", "get-url", "origin").removesuffix(".git").replace("git@github.com:", "https://github.com/")
    return f"{remote}/blob/{commit}/{path}"


def card(client, name, version, path):
    try:
        reason = card_refusal(git("status", "--porcelain", "--", path))
        commit = git("log", "-1", "--format=%H", "--", path)
    except (OSError, subprocess.CalledProcessError):
        reason, commit = "git is not available here", ""
    if reason or not commit:
        logger.error("Card %s not attached: %s", path, reason or "it was never committed")
        return 1
    # The registry keeps at most 5,000 characters of description, so the full card goes onto the version's run
    # as a file, and the description points to it and to the committed text
    mv = client.get_model_version(name, version)
    run_id = mv.tags.get("run_id") or mv.run_id
    client.log_artifact(run_id, path, "model_card")
    text = Path(path).read_text()
    intended = text.split("## Data")[0].strip()
    description = (f"Model card: {card_url(commit, path)}\nFull text: artifact model_card/{Path(path).name} "
                   f"on run {run_id}.\n\n{intended}")[:5000]
    client.update_model_version(name, version, description=description)
    client.set_model_version_tag(name, version, "model_card_commit", commit)
    logger.info("Attached %s (commit %s) to %s version %s", path, commit[:7], name, version)
    return 0


def show(client, name):
    if not client.search_registered_models(filter_string=f"name='{name}'"):
        logger.error("No model called %s is registered yet: run rul-registry register", name)
        return 1
    aliases = {}
    for alias, version in client.get_registered_model(name).aliases.items():
        aliases.setdefault(version, []).append(alias)
    for v in sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version)):
        run = client.get_run(v.tags.get("run_id") or v.run_id)
        m, p = run.data.metrics, run.data.params
        print(f"version {v.version:>3}  seed {p.get('seed'):>5}  rul_cap {p.get('rul_cap')}  PHM {m.get('holdout_phm', float('nan')):6.1f}  "
              f"RMSE {m.get('holdout_rmse', float('nan')):6.3f}  run {run.info.run_id[:8]}  {' '.join(aliases.get(v.version, []))}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Work with the engine_rul model registry.")
    sub = parser.add_subparsers(dest="command", required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--run-id")
    alias = sub.add_parser("alias")
    alias.add_argument("name")
    alias.add_argument("version")
    sub.add_parser("show")
    crd = sub.add_parser("card")
    crd.add_argument("version")
    crd.add_argument("--path", default="docs/model_card.md")
    args = parser.parse_args(argv)
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"]))
    client = MlflowClient()
    name = config["mlflow"]["model_name"]
    if args.command == "register":
        sys.exit(register(client, name, args.run_id))
    if args.command == "alias":
        previous = client.get_registered_model(name).aliases.get(args.name)
        client.set_registered_model_alias(name, args.name, args.version)
        logger.info("%s@%s -> version %s (was %s)", name, args.name, args.version, previous or "unset")
        sys.exit(0)
    if args.command == "card":
        sys.exit(card(client, name, args.version, args.path))
    sys.exit(show(client, name))


if __name__ == "__main__":
    main()
