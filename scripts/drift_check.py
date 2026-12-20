"""The drift plan (D-16). Diary Entry 2, the drift figure.

One fleet history on one time axis (10 cycles = 1 week): the 100 FD001 training engines enter service in weeks 0-19
with their out-of-fold predictions, then 100 FD002 engines (six flight regimes) join from week 30, scored by the
frozen FD001 model, under one weekly induction plan (predicted RUL <= 50, four hangar slots). Per week:
  inputs   share of flights outside the training regimes (the alert), and PSI of the model's top input feature on
           young engines
  output   PSI of predicted RUL on young engines (shown for comparison; Alert 2 uses the input PSI)
  metric   mean PHM score of that week's predictions (the gate metric, per flight because the number scored varies),
           true RUL <= 125: known only in hindsight, when engines fail or are inspected. RMSE stays in the report
  planner  engines due per week, and unscheduled failures: what the planner actually sees, and when labels arrive
Also replays FD002 with step 1 of the retraining trigger in place (a per-regime healthy baseline, no labels).

--shift FD003 replays FD003 instead: the same single regime as FD001, but a second fault mode (fan degradation),
the drift the regime alert cannot see. FD003 has only 100 engines, so all of them stream and step 1 is not replayed.

Run after rul-train.   python scripts/drift_check.py [--shift FD003]
                       -> reports/drift_check[_FD003].json, docs/monitoring/drift[_FD003].png
"""
import argparse
import json
import os
import platform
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
from engine_rul.scoring import phm_score  # noqa: E402
from engine_rul.tracking import git_state  # noqa: E402

MIN_FLIGHTS = 50       # weeks with fewer flights (the fleet's last stragglers) are left off the rate and RMSE lines
BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#6b6b68", "#e4e3df", "#fcfcfb"


def top_feature(bundle):
    """The model's most important input by gain: the feature whose drift matters most to the prediction."""
    gain = bundle["model"].booster_.feature_importance("gain")
    return bundle["feature_names"][int(np.argmax(gain))]


def timeline(config, bundle, cm, shift, fixed=False):
    """The combined fleet: FD001 (out of fold) then the shift set (frozen FD001 model, or step 1: per-regime baseline)."""
    seed, mon = config["seed"], config["monitoring"]
    top = top_feature(bundle)
    fd1 = cm[(cm.subset == config["train_set"]) & (cm.part == "train")]
    X1 = features(fd1, normalise(fd1, bundle["baseline"]))[bundle["feature_names"]]
    oof = out_of_fold(X1, np.minimum(fd1.rul.values, config["rul_cap"]), fd1.engine.values, config)
    o1 = fd1[["engine", "cycle", "rul", "regime"]].assign(pred=oof, feat=X1[top].values)

    fd2 = cm[(cm.subset == shift) & (cm.part == "train")]
    n = min(config["stream_engines"], fd2.engine.nunique())
    ids = np.sort(np.random.default_rng(seed).choice(fd2.engine.unique(), n, replace=False))
    st = fd2[fd2.engine.isin(ids)]
    if fixed:   # step 1: healthy baseline per regime from the other FD002 engines' first cycles (no failure labels)
        base = healthy_baseline(fd2[~fd2.engine.isin(ids)], bundle["health"])
        Z = normalise(st, base)
    else:       # frozen: the FD001 scaler applied to every regime (notebook Section 6)
        Z = normalise(st, bundle["baseline"], by_regime=False)
    X2 = features(st, Z)[bundle["feature_names"]]
    st = st[["engine", "cycle", "rul", "regime"]].assign(pred=bundle["model"].predict(X2), feat=X2[top].values)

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
    ref = o1[o1.cycle <= mon["young_cycles"]]
    fail_week = (entry + np.ceil(out.set_index("engine").stop / CHECK_EVERY)).where(out.set_index("engine").status == 2)
    t = pd.DataFrame({
        "flights": g.size(),
        "outside_regimes": g.regime.apply(lambda r: float((~r.isin(bundle["baseline"].index)).mean())),
        "young_flights": young.groupby("week").size(),
        "psi_young": young.groupby("week").pred.apply(lambda p: psi(ref.pred.values, p.values) if len(p) >= mon["psi_min_flights"] else np.nan),
        "psi_feature_young": young.groupby("week").feat.apply(lambda p: psi(ref.feat.values, p.values) if len(p) >= mon["psi_min_flights"] else np.nan),
        "rmse_hindsight": zone.groupby("week").apply(lambda d: float(np.sqrt(np.mean((d.pred - d.rul) ** 2)))),
        "phm_hindsight": zone.groupby("week").apply(lambda d: float(phm_score((d.pred - d.rul).values).mean())),
        "scored_flights": zone.groupby("week").size(),
        "engines_due": wk.inducted + wk.queued,
        "failures": wk.failed,
    }).fillna({"young_flights": 0, "scored_flights": 0})
    t["failures_shift"] = fail_week[fail_week.index.isin(entry.index[entry >= mon["shift_week"]])].value_counts().reindex(t.index, fill_value=0)
    return t, fail_week


def first(series):
    return int(series.index[series.values.argmax()]) if series.any() else None


def summarise(config, t, fail_week, entry, out, out_fixed, ids, shift, top):
    mon = config["monitoring"]
    pre, post = t.loc[: mon["shift_week"]], t.loc[mon["shift_week"] + 1:]
    alert = t.outside_regimes > mon["envelope_alert"]
    step1 = alert.astype(int).rolling(mon["step1_weeks"]).sum() == mon["step1_weeks"]   # the alert held N weeks in a row
    held = (t.psi_feature_young > mon["psi_alert"]).astype(int).rolling(mon["step1_weeks"]).sum() == mon["step1_weeks"]
    f2 = fail_week[fail_week.index.isin(ids)].dropna().sort_values()

    def cost(o, keep):
        return {k: round(float(v), 2) for k, v in policy_cost(o[o.engine.isin(keep)]).items()}

    fd1_ids = entry.index[~entry.index.isin(ids)]
    first_fail = int(f2.iloc[0]) if len(f2) else None
    return {
        "shift set": shift,
        "top input feature": top,
        "first shift flight week": int(entry[ids].min()) + 1,
        "normal period (weeks up to shift)": {"max outside_regimes": float(pre.outside_regimes.max()),
                                              "max psi_young": round(float(pre.psi_young.max()), 2),
                                              "max psi_feature_young": round(float(pre.psi_feature_young.max()), 2),
                                              "rmse_hindsight range": [round(float(pre.rmse_hindsight[pre.scored_flights >= MIN_FLIGHTS].min()), 1),
                                                                        round(float(pre.rmse_hindsight[pre.scored_flights >= MIN_FLIGHTS].max()), 1)],
                                              "phm_hindsight range": [round(float(pre.phm_hindsight[pre.scored_flights >= MIN_FLIGHTS].min()), 2),
                                                                       round(float(pre.phm_hindsight[pre.scored_flights >= MIN_FLIGHTS].max()), 2)],
                                              "engines_due median / max": [float(pre.loc[10:].engines_due.median()), int(pre.loc[10:].engines_due.max())]},
        "after the shift": {"outside_regimes, first shift week": round(float(post.outside_regimes.iloc[0]), 3),
                            "max outside_regimes": round(float(post.outside_regimes.max()), 3),
                            "psi_young range": [round(float(post.psi_young.min()), 2), round(float(post.psi_young.max()), 2)],
                            "psi_feature_young range": [round(float(post.psi_feature_young.min()), 2), round(float(post.psi_feature_young.max()), 2)],
                            "rmse_hindsight range": [round(float(post.rmse_hindsight[post.scored_flights >= MIN_FLIGHTS].min()), 1),
                                                     round(float(post.rmse_hindsight[post.scored_flights >= MIN_FLIGHTS].max()), 1)],
                            "phm_hindsight range": [round(float(post.phm_hindsight[post.scored_flights >= MIN_FLIGHTS].min()), 2),
                                                    round(float(post.phm_hindsight[post.scored_flights >= MIN_FLIGHTS].max()), 2)],
                            "engines_due, weeks 40-60": t.loc[40:60].engines_due.tolist()},
        "alert week (outside regimes > 5%)": first(alert),
        "backstop week (PSI of predicted RUL > 1.0)": first(t.psi_young > mon["psi_alert"]),
        "input PSI week (top feature > 1.0)": first(t.psi_feature_young > mon["psi_alert"]),
        "input PSI alert week (top feature > 1.0, 2 weeks running)": first(held),
        "warning time, input PSI alert to first shift-fleet failure (weeks)": first_fail - first(held) if first_fail and first(held) else None,
        "step 1 trigger week (alert 2 weeks running)": first(step1),
        "first / 5th / 10th shift-fleet failure week": [int(f2.iloc[i]) for i in (0, 4, 9) if i < len(f2)],
        "warning time, alert to first shift-fleet failure (weeks)": first_fail - first(alert) if first_fail and first(alert) else None,
        "FD001 engines (frozen plan)": cost(out, fd1_ids),
        f"{shift} engines, frozen FD001 model": cost(out, ids),
        f"{shift} engines, step 1 in place (per-regime baseline)": cost(out_fixed, ids) if out_fixed is not None else None,
    }


PANELS = ("regimes", "psi", "metric", "planner")
HEIGHTS = {"regimes": 1.1, "psi": 1, "metric": 1, "planner": 1.1}


def figure(config, t, s, path, panels=PANELS, size=(8.6, 9.0), k=1.0, slide=False, dpi=200):
    """The drift figure. The entry shows all four panels; a slide (scripts/slide_figs.py) draws the panels it needs at
    its own size, text and lines scaled by k, with shorter titles."""
    mon, shift = config["monitoring"], s["shift set"]
    plt.rcParams.update({"font.size": 9 * k, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlelocation": "left", "axes.titlesize": 9.5 * k, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(len(panels), 1, figsize=size, sharex=True, facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [HEIGHTS[p] for p in panels], "hspace": 0.55 if slide else 0.42})
    ax = dict(zip(panels, np.atleast_1d(axes)))
    w = t.index
    for a in ax.values():
        a.set_facecolor(SURFACE)
        a.grid(axis="y", color=GRID, lw=0.6 * k)
        a.spines[["top", "right"]].set_visible(False)
        a.axvline(s["first shift flight week"] - 0.5, color=MUTED, lw=k, ls=":")
        a.axvline(s["first / 5th / 10th shift-fleet failure week"][0] - 0.5, color=MUTED, lw=k, ls=":")
    joins, fails = s["first shift flight week"], s["first / 5th / 10th shift-fleet failure week"][0]
    alert_week = s["alert week (outside regimes > 5%)"]
    busy = t.flights >= MIN_FLIGHTS
    if slide:   # the warning window: the first alert that fires, to the first failure
        start = alert_week or s["input PSI alert week (top feature > 1.0, 2 weeks running)"]
        for a in ax.values():
            a.axvspan(start - 0.5, fails - 0.5, color=ORANGE, alpha=0.1, lw=0)
        where, y, va = ("metric", 0.92, "top") if "metric" in ax else ("psi", 0.04, "bottom")   # where the window is empty
        ax[where].text((start + fails) / 2 - 0.5, y, "%d weeks' warning" % (fails - start), color=ORANGE, fontsize=8 * k,
                       fontweight="bold", ha="center", va=va, transform=ax[where].get_xaxis_transform())

    if "regimes" in ax:
        a = ax["regimes"]
        if alert_week:
            a.text(joins - 1, 50, ("Alert 1, week %d ▸" % joins) if slide else "%s fleet joins (week %d), Alert 1 fires ▸" % (shift, joins),
                   color=INK, fontsize=8 * k, ha="right")
        else:
            a.text(joins + 1, 50, "◂ %s fleet joins (week %d): Alert 1 never fires" % (shift, joins), color=INK, fontsize=8 * k)
        a.plot(w[busy], 100 * t.outside_regimes[busy], color=BLUE, lw=2 * k)
        a.axhline(100 * mon["envelope_alert"], color=ORANGE, lw=1.2 * k, ls="--")
        a.text(1, 100 * mon["envelope_alert"] + 3, "Alert 1: 5%", color=INK, fontsize=8 * k)
        a.set_ylabel("% of flights")
        a.set_ylim(0, 100)
        a.set_title("ALERT 1 · " + ("share of flights outside the training regimes" if slide
                                    else "INPUT DRIFT · share of a week's flights outside the training regimes"))

    if "psi" in ax:
        a = ax["psi"]
        ok = t.psi_young.notna()
        a.plot(w[ok], t.psi_feature_young[ok], "s", ms=4 * k, mfc="none", color=INK,
               label=("input %s (Alert 2)" if slide else "input: top feature (%s), Alert 2") % s["top input feature"])
        a.plot(w[ok], t.psi_young[ok], "o", ms=4 * k, color=BLUE, label="prediction" if slide else "output: predicted RUL (for comparison)")
        a.axhline(mon["psi_alert"], color=ORANGE, lw=1.2 * k, ls="--")
        a.text(w.max() if slide else 1, mon["psi_alert"] * 1.35, "Alert 2: 1.0" if slide else "Alert 2: 1.0, two weeks running", color=INK, fontsize=8 * k,
               ha="right" if slide else "left")
        a.set_yscale("log")
        a.set_ylabel("PSI (log)")
        a.legend(fontsize=7.5 * k, frameon=False, loc="center right" if slide else "upper right")
        a.set_title("ALERT 2 · " + ("PSI on young engines" if slide
                                    else "INPUT DRIFT · PSI on young engines (weeks with ≥ %d young flights)" % mon["psi_min_flights"]))

    if "metric" in ax:
        a = ax["metric"]
        scored = t.scored_flights >= MIN_FLIGHTS
        a.plot(w[scored], t.phm_hindsight[scored], color=BLUE, lw=2 * k, ls=(0, (4, 2)))
        if alert_week:
            dip = t.phm_hindsight[scored].loc[joins:fails].idxmin()
            a.plot([dip], [t.phm_hindsight[dip]], "o", ms=6 * k, color=BLUE, mec=SURFACE, mew=2 * k)
            note = ("week %d: PHM %.1f, its lowest" % (dip, t.phm_hindsight[dip]) if slide else
                    "week %d: PHM %.1f per flight, its lowest,\nwhile %.0f%% of flights are out of regime" %
                    (dip, t.phm_hindsight[dip], 100 * t.outside_regimes[dip]))
            a.text(w.max() if slide else 1, 0.12 if slide else 0.92, note, fontsize=8 * k, color=INK, ha="right" if slide else "left",
                   va="bottom" if slide else "top", transform=a.get_xaxis_transform())
        a.set_yscale("log")
        a.set_ylabel("PHM per flight (log)")
        a.set_title(("LAGGING · the gate's PHM, known in hindsight" if slide else "MODEL METRIC (lagging) · "
                     + "the gate's PHM, per flight, true RUL ≤ 125: known in hindsight"))

    if "planner" in ax:
        a = ax["planner"]
        a.text(fails + 0.5, 0.92, ("◂ first failure, week %d" % fails) if slide else
               "◂ first %s failure (week %d)%s" % (shift, fails, ": %d weeks after Alert 1" % (fails - alert_week) if alert_week else ""),
               color=INK, fontsize=8 * k, transform=a.get_xaxis_transform())
        a.bar(w, t.failures_shift, color=ORANGE, width=0.8, label=("failures (%s)" if slide else "unscheduled failures (%s engines)") % shift)
        a.bar(w, t.failures - t.failures_shift, bottom=t.failures_shift, color=MUTED, width=0.8,
              label="failures (FD001)" if slide else "unscheduled failures (FD001 engines)")
        a.plot(w, t.engines_due.rolling(4, min_periods=1).mean(), color=BLUE, lw=2 * k,
               label="engines due" if slide else "engines due per week (4-week mean)")
        a.set_ylabel("engines")
        a.set_title("WHAT THE PLANNER SEES" + ("" if slide else " · " + ("the list goes quiet, then engines fail (when labels arrive)"
                                                                        if alert_week else "engines due, and failures (the first labels)")))
        a.legend(fontsize=7.5 * k, frameon=False, loc="center right" if slide else "upper left")
    list(ax.values())[-1].set_xlabel("week (10 cycles = 1 week)")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Replay a shifted fleet after FD001 on one time axis (D-16).")
    parser.add_argument("--shift", default=load_config()["shift_set"], help="the fleet that joins at shift_week (FD002 or FD003)")
    shift = parser.parse_args().shift
    suffix = "" if shift == "FD002" else f"_{shift}"
    fig_path, report_path = f"docs/monitoring/drift{suffix}.png", f"reports/drift_check{suffix}.json"
    commit, dirty = git_state()          # before the figure is written: the figure is tracked, so writing it dirties the tree
    config = load_config()
    bundle = load_bundle(os.environ.get("MODEL_PATH", config["model_path"]))
    cm = load_cmapss()
    cm["regime"] = assign_regime(cm)
    fleet, entry, out, wk, o1, ids = timeline(config, bundle, cm, shift)
    t, fail_week = weekly_table(config, bundle, fleet, entry, out, wk, o1)
    others = cm[(cm.subset == shift) & (cm.part == "train") & ~cm.engine.isin(ids)]
    out_fixed = timeline(config, bundle, cm, shift, fixed=True)[2] if len(others) else None
    s = summarise(config, t, fail_week, entry, out, out_fixed, ids, shift, top_feature(bundle))
    figure(config, t, s, fig_path)
    report = {"summary": s, "git commit": commit, "git dirty": dirty, "figure": fig_path, "machine": platform.machine(),
              "weekly": t.reset_index().round(4).to_dict(orient="records")}

    uri = os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    if uri.lower() != "none":
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(config["mlflow"]["experiment"])
        with mlflow.start_run(run_name=f"drift-check-{shift}") as run:
            mlflow.log_params({k: v for k, v in config["monitoring"].items()} | {"induction_threshold": config["induction_threshold"],
                                                                                "shift_set": shift})
            metrics = {"alert_week": s["alert week (outside regimes > 5%)"], "first_shift_failure_week": s["first / 5th / 10th shift-fleet failure week"][0],
                       "warning_weeks": s["warning time, alert to first shift-fleet failure (weeks)"],
                       "shift_failures_frozen": s[f"{shift} engines, frozen FD001 model"]["failures"],
                       "shift_failures_step1": (s[f"{shift} engines, step 1 in place (per-regime baseline)"] or {}).get("failures")}
            mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})
            mlflow.set_tags({"git_commit": commit, "git_dirty": dirty, "purpose": "drift_check (D-16)", "machine": platform.machine()})
            mlflow.log_artifact(fig_path)
            mlflow.log_dict(report, "drift_check.json")
            report["mlflow run"] = run.info.run_id
    Path("reports").mkdir(exist_ok=True)
    Path(report_path).write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({k: v for k, v in report.items() if k != "weekly"}, indent=2, default=float))


if __name__ == "__main__":
    main()
