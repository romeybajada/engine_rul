"""The drift plan (D-16). Diary Entry 2, the drift figure.

One fleet history on one time axis (10 cycles = 1 week): the 100 FD001 training engines enter service in weeks 0-19
with their out-of-fold predictions, then 100 FD002 engines (six flight regimes) join from week 30, scored by the
frozen FD001 model, under one weekly induction plan (predicted RUL <= 50, four hangar slots). Per week:
  inputs   share of flights outside the training regimes (the alert) and PSI of predicted RUL on young engines
           (the backstop: it also sees drift the regime check cannot, such as a new fault mode)
  metric   RMSE of that week's predictions, true RUL <= 125: known only in hindsight, when engines fail or are inspected
  planner  engines due per week, and unscheduled failures: what the planner actually sees, and when labels arrive
Also replays FD002 with step 1 of the retraining trigger in place (a per-regime healthy baseline, no labels).

Run after rul-train.   python scripts/drift_check.py -> reports/drift_check.json, docs/monitoring/drift.png
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine_rul.baseline import healthy_baseline, normalise  # noqa: E402
from engine_rul.config import load_config  # noqa: E402
from engine_rul.data import assign_regime, load_cmapss  # noqa: E402
from engine_rul.features import features  # noqa: E402
from engine_rul.model import load_bundle, out_of_fold  # noqa: E402
from engine_rul.policy import CHECK_EVERY, policy_cost, psi, simulate, weekly_rows  # noqa: E402
from engine_rul.tracking import git_state  # noqa: E402

FIGURE = "docs/monitoring/drift.png"
MIN_FLIGHTS = 50       # weeks with fewer flights (the fleet's last stragglers) are left off the rate and RMSE lines
BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#6b6b68", "#e4e3df", "#fcfcfb"


def timeline(config, bundle, cm, fixed=False):
    """The combined fleet: FD001 (out of fold) then FD002 (frozen FD001 model, or step 1: per-regime baseline)."""
    seed, mon = config["seed"], config["monitoring"]
    fd1 = cm[(cm.subset == config["train_set"]) & (cm.part == "train")]
    X1 = features(fd1, normalise(fd1, bundle["baseline"]))[bundle["feature_names"]]
    oof = out_of_fold(X1, np.minimum(fd1.rul.values, config["rul_cap"]), fd1.engine.values, config)
    o1 = fd1[["engine", "cycle", "rul", "regime"]].assign(pred=oof)

    fd2 = cm[(cm.subset == config["shift_set"]) & (cm.part == "train")]
    ids = np.sort(np.random.default_rng(seed).choice(fd2.engine.unique(), config["stream_engines"], replace=False))
    st = fd2[fd2.engine.isin(ids)]
    if fixed:   # step 1: healthy baseline per regime from the other FD002 engines' first cycles (no failure labels)
        base = healthy_baseline(fd2[~fd2.engine.isin(ids)], bundle["health"])
        Z = normalise(st, base)
    else:       # frozen: the FD001 scaler applied to every regime (notebook Section 6)
        Z = normalise(st, bundle["baseline"], by_regime=False)
    st = st[["engine", "cycle", "rul", "regime"]].assign(pred=bundle["model"].predict(features(st, Z)[bundle["feature_names"]]))

    e1 = pd.Series(np.random.default_rng(seed).integers(0, config["entry_weeks"], o1.engine.nunique()), index=sorted(o1.engine.unique()))
    e2 = pd.Series(mon["shift_week"] + np.random.default_rng(seed + 1).integers(0, config["entry_weeks"], len(ids)), index=ids)
    fleet, entry = pd.concat([o1, st]), pd.concat([e1, e2])
    out, wk = simulate(fleet[["engine", "cycle", "rul", "pred"]], entry, config["induction_threshold"])
    return fleet, entry, out, wk, o1, ids


def weekly_table(config, bundle, fleet, entry, out, wk, o1):
    mon = config["monitoring"]
    wf = weekly_rows(fleet, entry, out)
    g = wf.groupby("week")
    zone = wf[wf.rul <= config["rul_cap"]]
    young = wf[wf.cycle <= mon["young_cycles"]]
    ref = o1[o1.cycle <= mon["young_cycles"]].pred.values
    fail_week = (entry + np.ceil(out.set_index("engine").stop / CHECK_EVERY)).where(out.set_index("engine").status == 2)
    t = pd.DataFrame({
        "flights": g.size(),
        "outside_regimes": g.regime.apply(lambda r: float((~r.isin(bundle["baseline"].index)).mean())),
        "young_flights": young.groupby("week").size(),
        "psi_young": young.groupby("week").pred.apply(lambda p: psi(ref, p.values) if len(p) >= mon["psi_min_flights"] else np.nan),
        "rmse_hindsight": zone.groupby("week").apply(lambda d: float(np.sqrt(np.mean((d.pred - d.rul) ** 2)))),
        "scored_flights": zone.groupby("week").size(),
        "engines_due": wk.inducted + wk.queued,
        "failures": wk.failed,
    }).fillna({"young_flights": 0, "scored_flights": 0})
    t["failures_fd002"] = fail_week[fail_week.index.isin(entry.index[entry >= mon["shift_week"]])].value_counts().reindex(t.index, fill_value=0)
    return t, fail_week


def first(series):
    return int(series.index[series.values.argmax()]) if series.any() else None


def summarise(config, t, fail_week, entry, out, out_fixed, ids):
    mon = config["monitoring"]
    pre, post = t.loc[: mon["shift_week"]], t.loc[mon["shift_week"] + 1:]
    alert = t.outside_regimes > mon["envelope_alert"]
    step1 = alert.astype(int).rolling(mon["step1_weeks"]).sum() == mon["step1_weeks"]   # the alert held N weeks in a row
    f2 = fail_week[fail_week.index.isin(ids)].dropna().sort_values()

    def cost(o, keep):
        return {k: round(float(v), 2) for k, v in policy_cost(o[o.engine.isin(keep)]).items()}

    fd1_ids = entry.index[~entry.index.isin(ids)]
    return {
        "first FD002 flight week": int(entry[ids].min()) + 1,
        "normal period (weeks up to shift)": {"max outside_regimes": float(pre.outside_regimes.max()),
                                              "max psi_young": round(float(pre.psi_young.max()), 2),
                                              "rmse_hindsight range": [round(float(pre.rmse_hindsight[pre.scored_flights >= MIN_FLIGHTS].min()), 1),
                                                                        round(float(pre.rmse_hindsight[pre.scored_flights >= MIN_FLIGHTS].max()), 1)],
                                              "engines_due median / max": [float(pre.loc[10:].engines_due.median()), int(pre.loc[10:].engines_due.max())]},
        "after the shift": {"outside_regimes, first FD002 week": round(float(post.outside_regimes.iloc[0]), 3),
                            "min psi_young": round(float(post.psi_young.min()), 2),
                            "engines_due, weeks 40-60": t.loc[40:60].engines_due.tolist()},
        "alert week (outside regimes > 5%)": first(alert),
        "backstop week (PSI > 1.0)": first(t.psi_young > mon["psi_alert"]),
        "step 1 trigger week (alert 2 weeks running)": first(step1),
        "first / 5th / 10th FD002 failure week": [int(f2.iloc[i]) for i in (0, 4, 9)],
        "warning time, alert to first FD002 failure (weeks)": int(f2.iloc[0]) - first(alert),
        "FD001 engines (frozen plan)": cost(out, fd1_ids),
        "FD002 engines, frozen FD001 model": cost(out, ids),
        "FD002 engines, step 1 in place (per-regime baseline)": cost(out_fixed, ids),
    }


def figure(config, t, s):
    mon = config["monitoring"]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlelocation": "left", "axes.titlesize": 9.5, "axes.titleweight": "bold"})
    fig, ax = plt.subplots(4, 1, figsize=(8.6, 9.0), sharex=True, facecolor=SURFACE,
                           gridspec_kw={"height_ratios": [1.1, 1, 1, 1.1], "hspace": 0.42})
    w = t.index
    for a in ax:
        a.set_facecolor(SURFACE)
        a.grid(axis="y", color=GRID, lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
        a.axvline(s["first FD002 flight week"] - 0.5, color=MUTED, lw=1, ls=":")
        a.axvline(s["first / 5th / 10th FD002 failure week"][0] - 0.5, color=MUTED, lw=1, ls=":")
    joins, fails = s["first FD002 flight week"], s["first / 5th / 10th FD002 failure week"][0]
    ax[0].text(joins - 1, 50, "FD002 fleet joins (week %d), alert fires ▸" % joins, color=INK, fontsize=8, ha="right")
    ax[3].text(fails + 0.5, 0.92, "◂ first FD002 failure (week %d): %d weeks after the alert" % (fails, fails - s["alert week (outside regimes > 5%)"]),
               color=INK, fontsize=8, transform=ax[3].get_xaxis_transform())
    busy = t.flights >= MIN_FLIGHTS

    ax[0].plot(w[busy], 100 * t.outside_regimes[busy], color=BLUE, lw=2)
    ax[0].axhline(100 * mon["envelope_alert"], color=ORANGE, lw=1.2, ls="--")
    ax[0].text(1, 100 * mon["envelope_alert"] + 3, "alert: 5%", color=INK, fontsize=8)
    ax[0].set_ylabel("% of flights")
    ax[0].set_ylim(0, 100)
    ax[0].set_title("INPUT DRIFT (leading) · share of a week's flights outside the training regimes")

    ok = t.psi_young.notna()
    ax[1].plot(w[ok], t.psi_young[ok], "o", ms=4, color=BLUE)
    ax[1].axhline(mon["psi_alert"], color=ORANGE, lw=1.2, ls="--")
    ax[1].text(1, mon["psi_alert"] * 1.35, "backstop: 1.0", color=INK, fontsize=8)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("PSI (log)")
    ax[1].set_title("INPUT DRIFT, backstop · PSI of predicted RUL on young engines (weeks with ≥ %d young flights)" % mon["psi_min_flights"])

    scored = t.scored_flights >= MIN_FLIGHTS
    ax[2].plot(w[scored], t.rmse_hindsight[scored], color=BLUE, lw=2, ls=(0, (4, 2)))
    dip = t.rmse_hindsight[scored].loc[joins:fails].idxmin()
    ax[2].plot([dip], [t.rmse_hindsight[dip]], "o", ms=6, color=BLUE, mec=SURFACE, mew=2)
    ax[2].annotate("week %d: RMSE %.0f, its lowest, while %.0f%% of flights are out of regime" %
                   (dip, t.rmse_hindsight[dip], 100 * t.outside_regimes[dip]), (dip, t.rmse_hindsight[dip]),
                   xytext=(dip + 2, 1.5), fontsize=8, color=INK, va="bottom")
    ax[2].set_ylim(0, None)
    ax[2].set_ylabel("RMSE (cycles)")
    ax[2].set_title("MODEL METRIC (lagging) · RMSE per week, true RUL ≤ 125: known only in hindsight")

    ax[3].bar(w, t.failures_fd002, color=ORANGE, width=0.8, label="unscheduled failures (FD002 engines)")
    ax[3].bar(w, t.failures - t.failures_fd002, bottom=t.failures_fd002, color=MUTED, width=0.8, label="unscheduled failures (FD001 engines)")
    ax[3].plot(w, t.engines_due.rolling(4, min_periods=1).mean(), color=BLUE, lw=2, label="engines due per week (4-week mean)")
    ax[3].set_ylabel("engines")
    ax[3].set_xlabel("week (10 cycles = 1 week)")
    ax[3].set_title("WHAT THE PLANNER SEES · the list goes quiet, then engines fail (when labels arrive)")
    ax[3].legend(fontsize=7.5, frameon=False, loc="upper left")
    Path(FIGURE).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    config = load_config()
    bundle = load_bundle(os.environ.get("MODEL_PATH", config["model_path"]))
    cm = load_cmapss()
    cm["regime"] = assign_regime(cm)
    fleet, entry, out, wk, o1, ids = timeline(config, bundle, cm)
    t, fail_week = weekly_table(config, bundle, fleet, entry, out, wk, o1)
    out_fixed = timeline(config, bundle, cm, fixed=True)[2]
    s = summarise(config, t, fail_week, entry, out, out_fixed, ids)
    figure(config, t, s)
    commit, dirty = git_state()
    report = {"summary": s, "git commit": commit, "git dirty": dirty, "figure": FIGURE,
              "weekly": t.reset_index().round(4).to_dict(orient="records")}

    uri = os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    if uri.lower() != "none":
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(config["mlflow"]["experiment"])
        with mlflow.start_run(run_name="drift-check") as run:
            mlflow.log_params({k: v for k, v in config["monitoring"].items()} | {"induction_threshold": config["induction_threshold"]})
            mlflow.log_metrics({"alert_week": s["alert week (outside regimes > 5%)"], "first_fd002_failure_week": s["first / 5th / 10th FD002 failure week"][0],
                                "warning_weeks": s["warning time, alert to first FD002 failure (weeks)"],
                                "fd002_failures_frozen": s["FD002 engines, frozen FD001 model"]["failures"],
                                "fd002_failures_step1": s["FD002 engines, step 1 in place (per-regime baseline)"]["failures"]})
            mlflow.set_tags({"git_commit": commit, "git_dirty": dirty, "purpose": "drift_check (D-16)"})
            mlflow.log_artifact(FIGURE)
            mlflow.log_dict(report, "drift_check.json")
            report["mlflow run"] = run.info.run_id
    Path("reports").mkdir(exist_ok=True)
    Path("reports/drift_check.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({k: v for k, v in report.items() if k != "weekly"}, indent=2, default=float))


if __name__ == "__main__":
    main()
