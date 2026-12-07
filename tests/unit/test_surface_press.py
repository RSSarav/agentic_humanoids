import pytest

from agentic_humanoids.eval.surface_press import score_surface_press


def score(trace):
    return score_surface_press(trace, dwell_s=1, release_dwell_s=1, max_gap_s=1)


@pytest.mark.parametrize(("states", "outcome"), [
    ([False, True, True, False, False], "passed"),
    ([False, False, False], "failed"),
    ([False, True, False, True, False], "failed"),
    ([False, True, True, True], "failed"),
    ([False, True, True, False], "failed"),
    ([False, True, True, False, False, True], "failed"),
    ([True, True, False, False], "unscored"),
])
def test_contact_outcomes(states, outcome):
    result = score(list(enumerate(states)))
    assert result.outcome == outcome
    if outcome == "passed":
        assert (result.contact_s, result.release_s) == (1, 3)


@pytest.mark.parametrize("trace", [
    [], [(0, False)], [(0, False), (0, True)], [(1, False), (0, True)],
    [(0, False), (2, True)], [(0, False), (float("nan"), True)],
    [(0, False), (1, None)],
    [(0, False), (1, True), (2, True), (3, False), (4, False), (6, False)],
])
def test_unusable_evidence(trace):
    assert score(trace).outcome == "unscored"


def test_invalid_protocol():
    with pytest.raises(ValueError):
        score_surface_press([], dwell_s=0, release_dwell_s=1, max_gap_s=1)
