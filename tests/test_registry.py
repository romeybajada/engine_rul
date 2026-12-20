from engine_rul.registry import card_refusal, refusal

GOOD = {"gate_passed": "true", "git_dirty": "false", "machine": "x86_64"}


def test_a_passing_committed_x86_run_may_be_registered():
    assert refusal(GOOD) is None


def test_a_run_that_failed_the_gate_is_refused():
    assert "failed the gate" in refusal({**GOOD, "gate_passed": "false"})


def test_a_run_from_uncommitted_code_is_refused():
    assert "uncommitted" in refusal({**GOOD, "git_dirty": "true"})


def test_a_mac_run_is_refused():
    assert "arm64" in refusal({**GOOD, "machine": "arm64"})


def test_a_run_without_the_tags_is_refused():
    assert refusal({}) is not None


def test_a_committed_card_may_be_attached():
    assert card_refusal("") is None


def test_an_edited_card_is_refused():
    assert "uncommitted" in card_refusal(" M docs/model_card.md")
