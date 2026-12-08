from datetime import UTC, datetime, timedelta

import pandas as pd

from flightops.live.review import path_window, sample, takeoff_time, trim_to_flight

T = datetime(2026, 12, 6, 12, tzinfo=UTC)


def event(kind: str, subject: str = "a1", **change: object) -> dict[str, object]:
    return {"event_id": f"{kind}-{subject}", "kind": kind, "subject": subject, "icao24": "a1",
            "first_seen": T, "last_seen": T + timedelta(minutes=20),
            "severity": "high"} | change  # fmt: skip


def test_sample_takes_unreviewed_recent_events_per_kind_and_is_repeatable() -> None:
    events = pd.DataFrame(
        [event("holding", f"h{i}") for i in range(5)]
        + [event("holding", "old", first_seen=T - timedelta(days=1))]
        + [event("emergency", "e1")]
        + [event("signal_lost", "info", severity="info")]  # recorded, not an alarm
    )
    picked = sample(events, {"holding-h0"}, T - timedelta(hours=1), per_kind=2)
    assert picked["kind"].value_counts().to_dict() == {"holding": 2, "emergency": 1}
    assert not picked["event_id"].isin(["holding-h0", "holding-old"]).any()
    again = sample(events, {"holding-h0"}, T - timedelta(hours=1), per_kind=2)
    assert picked["event_id"].tolist() == again["event_id"].tolist()


def test_path_window_depends_on_the_kind() -> None:
    assert takeoff_time("a1@202612060930") == datetime(2026, 12, 6, 9, 30, tzinfo=UTC)
    assert takeoff_time("ATL@2026120612") is None
    start, end = path_window(event("signal_lost")) or (None, None)
    assert (start, end) == (T - timedelta(hours=2), T + timedelta(minutes=20, hours=3))
    start, _ = path_window(event("diversion", "a1@202612060930")) or (None, None)
    assert start == datetime(2026, 12, 6, 9, 20, tzinfo=UTC)
    assert path_window(event("airport_slowdown", "ATL@2026120612")) is None


def test_whole_flight_paths_stop_at_the_first_landing() -> None:
    points = pd.DataFrame({"on_ground": [True, False, False, True, True, False]})
    assert trim_to_flight(points).index.tolist() == [0, 1, 2, 3]
