"""Slide versions of the drift figures (Entry 2 deck, slides 6 and 7). The same panels as docs/monitoring/drift*.png,
drawn by the same code from the same reports, but only the panels each slide needs, at the size they appear on the
slide (1 px = 1 slide px), so the text can be read when projected.

Run after drift_check.   python scripts/slide_figs.py
                         -> docs/monitoring/slides/drift.png (FD002: Alert 1, the metric, the planner)
                            docs/monitoring/slides/drift_FD003.png (FD003: Alert 2, the planner)
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from drift_check import figure  # noqa: E402
from engine_rul.config import load_config  # noqa: E402

SLIDES = {"drift": ("reports/drift_check.json", ("regimes", "metric", "planner"), (9.8, 5.92)),
          "drift_FD003": ("reports/drift_check_FD003.json", ("psi", "planner"), (7.6, 5.6))}


def main():
    config = load_config()
    for name, (report, panels, size) in SLIDES.items():
        r = json.loads(Path(report).read_text())
        t = pd.DataFrame(r["weekly"]).set_index("week")
        path = f"docs/monitoring/slides/{name}.png"
        figure(config, t, r["summary"], path, panels, size, k=1.65, slide=True, dpi=100)
        print(path, "from run", r.get("mlflow run"), "at", r["git commit"][:7], "dirty", r["git dirty"])


if __name__ == "__main__":
    main()
