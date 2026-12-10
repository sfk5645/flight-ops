from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest

from flightops.live.grading import attach_landings, grade_day, score_rows, scores_key
from flightops.storage import LakeStorage, lake_key
from flightops.tracking.daily import tracked_flights_key

DAY = date(2026, 11, 30)
T0 = datetime(2026, 11, 30, 12, tzinfo=UTC)


def prediction(icao24: str, minute: int, p50: float, **change: Any) -> dict[str, Any]:
    row = {
        "predicted_at": T0 + timedelta(minutes=minute),
        "icao24": icao24,
        "first_air_time": T0 - timedelta(hours=1),
        "position_time": T0 + timedelta(minutes=minute - 1),
        "carrier": "DL",
        "origin": "ATL",
        "latitude": 33.0,
        "longitude": -84.0,
        "dest": "LGA",
        "minutes_p10": p50 - 5,
        "minutes_p50": p50,
        "minutes_p90": p50 + 5,
        "model_version": "3",
    }
    return row | change


def tracked(icao24: str, landing_minute: float | None, **change: Any) -> dict[str, Any]:
    row = {
        "icao24": icao24,
        "first_air_time": T0 - timedelta(hours=1),
        "dest": "LGA",
        "dest_how": "seen",
        "landing_time": None if landing_minute is None else T0 + timedelta(minutes=landing_minute),
    }
    return row | change


def graded(predictions: list[dict[str, Any]], flights: list[dict[str, Any]]) -> list[dict]:
    schema = pa.Table.from_pylist([tracked("x", 1)]).schema
    return attach_landings(
        pa.Table.from_pylist(predictions), pa.Table.from_pylist(flights, schema=schema)
    ).to_pylist()


def test_answer_is_minutes_from_the_position_to_the_detected_landing() -> None:
    rows = graded([prediction("a1", 5, 30.0)], [tracked("a1", landing_minute=34)])
    assert rows[0]["outcome"] == "graded"
    assert rows[0]["minutes_to_landing"] == pytest.approx(30.0)


def test_the_same_position_counts_once() -> None:
    same = prediction("a1", 10, 30.0, position_time=T0)
    later_run = prediction("a1", 15, 31.0, position_time=T0)
    rows = graded([later_run, same], [tracked("a1", 30)])
    assert len(rows) == 1
    assert rows[0]["minutes_p50"] == 30.0  # the first run's prediction


def test_untracked_or_unknown_landings_are_not_graded() -> None:
    rows = graded(
        [prediction("a1", 5, 30.0), prediction("b2", 5, 30.0), prediction("c3", 5, 30.0)],
        [tracked("b2", None), tracked("c3", 40, dest_how="inferred_ambiguous")],
    )
    outcomes = {r["icao24"]: r["outcome"] for r in rows}
    assert outcomes == {
        "a1": "flight_not_tracked",
        "b2": "landing_unknown",
        "c3": "landing_unknown",
    }
    assert all(r["minutes_to_landing"] is None for r in rows)


def test_scores_by_slice() -> None:
    rows = graded(
        [prediction("a1", 5, 10.0), prediction("b2", 5, 100.0), prediction("c3", 5, 50.0)],
        [tracked("a1", 16), tracked("b2", 94), tracked("c3", 54, dest="BOS")],
    )
    scores = score_rows(pd.DataFrame(rows), DAY).set_index(["slice", "value"])
    overall = scores.loc[("all", "all")]
    assert overall["moments"] == 3
    assert overall["mae"] == pytest.approx(4.0)  # predicted 10/100/50, landed in 12/90/50
    assert scores.loc[("minutes_to_landing", "0-15"), "moments"] == 1
    assert scores.loc[("dest_guess", "wrong"), "moments"] == 1


def test_grade_day_writes_the_daily_file_and_scores(lake: LakeStorage) -> None:
    run = pa.Table.from_pylist([prediction("a1", 5, 30.0)])
    key = lake_key("silver", "inflight_predictions", "1.parquet", date=DAY.isoformat())
    lake.write_parquet(key, run)
    lake.write_parquet(tracked_flights_key(DAY - timedelta(days=1)),
                       pa.Table.from_pylist([tracked("a1", 34)]))  # fmt: skip
    scores, outcomes = grade_day(lake, DAY)
    assert outcomes["champion"].to_dict() == {"graded": 1}
    assert lake.exists(scores_key(DAY))
    assert scores.iloc[0]["mae"] == pytest.approx(0.0)
