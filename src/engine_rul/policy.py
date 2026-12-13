"""The operating point and the drift monitor. Notebook Section 4: simulate, policy_cost; Section 5: psi;
Section 6: weekly_rows. Unchanged, with the CAPITALS from config.yaml."""
import numpy as np
import pandas as pd

from engine_rul.config import load_config

_c = load_config()
CHECK_EVERY = _c["check_every"]
HANGAR_SLOTS_PER_WEEK = _c["hangar_slots_per_week"]
COST_UNSCHEDULED_EUR = _c["cost_unscheduled_eur"]
COST_WASTED_CYCLE_EUR = _c["cost_wasted_cycle_eur"]


def simulate(frame: pd.DataFrame, entry: pd.Series, thr: float, slots=HANGAR_SLOTS_PER_WEEK):
    """Weekly reviews: induct engines with predicted RUL <= thr, at most `slots` a week (lowest prediction first).
    frame: engine, cycle, rul, pred (one row per cycle). Returns per-engine outcomes and per-week inductions / queue."""
    lives = frame.groupby("engine").cycle.max()
    engines, L = lives.index.values, lives.values
    P = frame[frame.cycle % CHECK_EVERY == 0].pivot(index="engine", columns="cycle", values="pred").reindex(engines).values
    start = entry.reindex(engines).values
    status, at = np.zeros(len(engines), int), np.full(len(engines), -1)    # 0 flying, 1 inducted, 2 failed
    weeks = []
    for w in range(1, int(start.max() + L.max() // CHECK_EVERY + 2)):
        c = (w - start) * CHECK_EVERY                                     # cycles flown at this review
        flying = (status == 0) & (c >= CHECK_EVERY)
        failed = flying & (c > L)
        status[failed], at[failed] = 2, L[failed]
        idx = np.flatnonzero(flying & ~failed)
        p = P[idx, c[idx] // CHECK_EVERY - 1]
        due = idx[p <= thr][np.argsort(p[p <= thr])]
        take = due[:slots] if slots else due
        status[take], at[take] = 1, c[take]
        weeks.append({"week": w, "inducted": len(take), "queued": len(due) - len(take), "failed": int(failed.sum())})
    out = pd.DataFrame({"engine": engines, "life": L, "status": status, "stop": at})
    out["wasted"] = np.where(out.status == 1, out.life - out.stop, 0)
    return out, pd.DataFrame(weeks).set_index("week")


def policy_cost(out):
    return {"failures": int((out.status == 2).sum()), "wasted cycles / engine": out.wasted.mean(),
            "cost / engine (k€)": (COST_UNSCHEDULED_EUR * (out.status == 2).sum() + COST_WASTED_CYCLE_EUR * out.wasted.sum()) / len(out) / 1e3}


def weekly_rows(frame, entry, out):
    """Cycles actually flown each week (engines stop flying once inducted or failed)."""
    o = out.set_index("engine")
    stop = o.stop.where(o.status > 0, np.inf)
    f = frame[frame.cycle <= frame.engine.map(stop)]
    return f.assign(week=f.engine.map(entry) + (f.cycle - 1) // CHECK_EVERY + 1)


def psi(ref, cur, bins=10):                       # Task 02's PSI, unchanged
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1))); edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-6
    return float(np.sum((c - r) * np.log(c / r)))
