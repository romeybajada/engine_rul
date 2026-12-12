from engine_rul.config import load_config
from engine_rul.gate import check, holdout_metrics

GATE = load_config()["gate"]


def passing():
    # the given model on linux/amd64 (ADR 0003): PHM 238, worst engine 30.8 late, RMSE 13.17
    return {"phm": 238.0, "late_over_danger": 0, "rmse": 13.17, "late_share": 0.59}


def test_given_model_passes():
    assert check(passing(), GATE) == []


def test_phm_above_threshold_fails():
    assert len(check({**passing(), "phm": GATE["phm_max"] + 1}, GATE)) == 1


def test_phm_at_threshold_passes():
    assert check({**passing(), "phm": GATE["phm_max"]}, GATE) == []


def test_one_engine_past_the_danger_line_fails():
    assert "safety floor" in check({**passing(), "late_over_danger": 1}, GATE)[0]


def test_rmse_sanity_check_fails_a_useless_model():
    assert "sanity check" in check({**passing(), "rmse": 36.8}, GATE)[0]


def test_late_over_danger_counts_only_late_errors():
    # 41 late counts; 41 early and exactly 40 late do not
    m = holdout_metrics([141, 59, 140], [100, 100, 100], danger=40)
    assert m["late_over_danger"] == 1


REPRO = load_config()["reproduction"]


def test_reference_model_reproduces_on_the_official_platform():
    from engine_rul.gate import reproduces
    assert reproduces({"rmse": 13.1659, "phm": 238.046}, REPRO, official=True) == []


def test_a_silent_change_fails_on_the_official_platform_but_only_warns_elsewhere():
    # a change of 0.05 RMSE passes the quality gate easily, but it is not the same model
    from engine_rul.gate import reproduces
    changed = {"rmse": 13.2159, "phm": 238.05}
    assert len(reproduces(changed, REPRO, official=True)) == 1
    assert reproduces(changed, REPRO, official=False) == []
