import pandas as pd

from engine_rul.policy import simulate


def test_simulate_inducts_the_lowest_predictions_first_within_the_slots():
    # four engines due at the first review (predicted 5, 10, 20, 30 <= T = 50), two slots: the two lowest go in
    frame = pd.DataFrame([{"engine": e, "cycle": c, "rul": 200 - c, "pred": p}
                          for e, p in zip("abcd", [30, 5, 20, 10]) for c in range(1, 201)])
    out, weeks = simulate(frame, pd.Series(0, index=list("abcd")), thr=50, slots=2)
    assert set(out[out.status == 1].sort_values("stop").engine[:2]) == {"b", "d"}
    assert weeks.loc[1, "inducted"] == 2 and weeks.loc[1, "queued"] == 2


def test_an_engine_nobody_lists_fails_in_service():
    frame = pd.DataFrame([{"engine": "a", "cycle": c, "rul": 30 - c, "pred": 999.0} for c in range(1, 31)])
    out, _ = simulate(frame, pd.Series(0, index=["a"]), thr=50)
    assert out.status.iloc[0] == 2          # 2 = failed
