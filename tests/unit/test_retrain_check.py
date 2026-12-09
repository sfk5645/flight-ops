from datetime import date

from flightops.flows.retrain_check import decide

TESTED_TO = date(2026, 12, 7)


def test_waits_for_a_challenger_in_shadow_mode() -> None:
    d = decide("4", "5", "waiting", TESTED_TO, date(2026, 12, 30))
    assert not d.retrain and "shadow" in d.reason
    # a challenger that failed shadow mode doesn't block a new one
    assert decide("4", "5", "failed", TESTED_TO, date(2026, 12, 30)).retrain


def test_needs_two_weeks_of_new_tracking() -> None:
    assert not decide("4", None, None, TESTED_TO, date(2026, 12, 20)).retrain
    assert decide("4", None, None, TESTED_TO, date(2026, 12, 21)).retrain
    # the challenger alias left on the champion after a promotion is no challenger
    assert decide("4", "4", "passed", TESTED_TO, date(2026, 12, 21)).retrain
