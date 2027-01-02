"""The knowledge ablation's figure (Entry 3, task 15, D-23): each step's change in RMSE with its 95% interval.

Reads the exported report, so the figure shows exactly the numbers in docs/mlflow. A filled dot is a step whose whole
interval is below 0, the decision rule fixed before the runs; a hollow dot is no evidence either way.

python scripts/kb_ablation_fig.py [out.png] -> reports/kb_ablation.png by default
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#0b0b0b", "#6b6b68", "#e4e3df", "#fcfcfb"   # drift_check.py's
REPORT = Path("docs/mlflow/reports/kb_ablation.json")
LABELS = {"A -> B": "A → B   + regime", "B -> C": "B → C   + fault mode, 1.0", "B -> D": "B → D   + fault mode, 1.1",
          "C -> D": "C → D   1.0 → 1.1"}


def main(out="reports/kb_ablation.png"):
    r = json.loads(REPORT.read_text())
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True, facecolor=SURFACE)
    for a, fleet in zip(axes, ["FD004", "FD001"]):
        steps = r[fleet]["steps"][::-1]
        a.set_facecolor(SURFACE)
        a.axvline(0, color=MUTED, lw=1)
        a.grid(axis="x", color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for y, s in enumerate(steps):
            lo, hi = s["95% interval"]
            helps = s["verdict"] == "helps"
            a.plot([lo, hi], [y, y], color=BLUE if helps else MUTED, lw=2, solid_capstyle="round")
            a.plot(s["delta RMSE"], y, "o", ms=8, color=BLUE if helps else MUTED, mfc=BLUE if helps else SURFACE,
                   mec=BLUE if helps else MUTED, mew=2)
            value = f"{s['delta RMSE']:+.2f}".replace("-", "−")
            a.text(s["delta RMSE"], y + 0.18, value, va="bottom", ha="center", fontsize=8, color=INK)
        a.set_yticks(range(len(steps)), [LABELS[s["step"]] for s in steps])
        a.set_ylim(-0.5, len(steps) - 0.2)
        a.set_title(f"{fleet}: {r[fleet]['test engines']} frozen test engines", fontsize=9, color=INK, loc="left", pad=8)
        for side in ("top", "right", "left"):
            a.spines[side].set_visible(False)
        a.tick_params(axis="y", length=0)
    axes[0].set_xlim(-6.4, 2.6)
    axes[1].set_xlim(-6.4, 2.6)
    fig.supxlabel("change in RMSE, cycles (below 0 = better)", fontsize=9, color=INK, y=0.02)
    fig.text(0.01, -0.08, f"Mean over seeds {', '.join(map(str, r['settings']['seeds']))}; bars: 95% paired bootstrap "
             f"interval over test engines ({r['settings']['n_boot']:,} draws). Filled: the whole interval is below 0. "
             f"linux/amd64, commit {r['git_commit'][:7]}, knowledge {r['kg_version']} ({r['kg_sha256'][:12]}).",
             fontsize=7, color=MUTED, wrap=True)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
