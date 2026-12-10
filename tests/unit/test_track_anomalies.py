from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from flightops.models.anomaly import isolation_forest as forest
from flightops.models.anomaly.track_features import FEATURES, track_features

T0 = datetime(2026, 11, 28, 12, tzinfo=UTC)
AIRPORTS = pa.table({"iata": ["ATL", "MCO"], "latitude": [33.64, 28.43],
                     "longitude": [-84.43, -81.31]})  # fmt: skip


def flight_rows(icao24: str, path: list[tuple[float, float]]) -> tuple[dict, list[dict]]:
    """A 90-minute ATL->MCO flight whose 15-minute positions follow `path`."""
    flight = {"icao24": icao24, "callsign": "DAL1", "airline_icao": "DAL", "origin": "ATL",
              "origin_how": "seen", "dest": "MCO", "dest_how": "seen", "first_air_time": T0,
              "takeoff_time": T0, "landing_time": T0 + timedelta(minutes=90)}  # fmt: skip
    points = [{"icao24": icao24, "first_air_time": T0,
               "position_time": T0 + timedelta(minutes=15 * i), "latitude": lat,
               "longitude": lon, "altitude_m": 10000.0, "speed_ms": 220.0,
               "track_deg": 150.0 + (90.0 * (i % 2) if len(set(path)) < len(path) else 0)}
              for i, (lat, lon) in enumerate(path)]  # fmt: skip
    return flight, points


def features(*flights: tuple[dict, list[dict]]) -> pd.DataFrame:
    return (
        track_features(
            pa.Table.from_pylist([f for f, _ in flights]),
            pa.Table.from_pylist([p for _, ps in flights for p in ps]),
            AIRPORTS,
        )
        .to_pandas()
        .set_index("icao24")
    )


STRAIGHT = [(33.64 - 0.87 * i, -84.43 + 0.52 * i) for i in range(1, 6)]
# circles back and forth over the same spot halfway
CIRCLING = [(31.0, -83.0), (31.5, -83.5), (31.0, -83.0), (31.5, -83.5), (29.5, -82.0)]


def test_a_circling_flight_flies_further_and_turns_more() -> None:
    rows = features(flight_rows("straight", STRAIGHT), flight_rows("circling", CIRCLING))
    assert rows.loc["straight", "path_ratio"] == pytest.approx(1.0, abs=0.05)
    assert rows.loc["circling", "path_ratio"] > 1.3
    assert rows.loc["circling", "turn_deg_per_hour"] > rows.loc["straight", "turn_deg_per_hour"]


def test_flights_that_never_climb_to_airliner_height_are_left_out() -> None:
    # training and small planes with airline-style callsigns fly odd shapes on purpose (Dec 10)
    low_flight, low_points = flight_rows("low", CIRCLING)
    low_points = [p | {"altitude_m": 1800.0} for p in low_points]
    rows = features(flight_rows("straight", STRAIGHT), (low_flight, low_points))
    assert rows.index.tolist() == ["straight"]


def synthetic(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = pd.DataFrame({f: rng.normal(1.0, 0.02, n) for f in FEATURES})
    rows["origin"], rows["dest"] = "ATL", "MCO"
    rows["route_km"] = 650.0
    rows["duration_min"] = rng.normal(90, 5, n)
    rows["max_detour_km"] = rng.normal(20, 5, n)
    rows["path_ratio"] = rng.normal(1.03, 0.01, n)
    return rows


def test_the_forest_flags_a_flight_unlike_its_route() -> None:
    model = forest.train(synthetic(5000, 1), date(2026, 11, 28))
    odd = synthetic(1, 2).assign(path_ratio=2.5, duration_min=200.0, max_detour_km=300.0)
    scored = model.flag(pd.concat([synthetic(200, 3), odd], ignore_index=True))
    assert scored["flagged"].iloc[-1]
    assert scored["flagged"].iloc[:-1].mean() < 0.02
    reason = forest.explain(scored.tail(1), model.prepare(synthetic(5000, 1)))[0]
    assert reason.startswith("route_")


def test_rare_routes_are_judged_against_similar_distances(lake: object) -> None:
    rows = synthetic(3000, 4)
    model = forest.train(rows, date(2026, 11, 28))
    # a route never seen in training, but of the same length and shape, is not unusual
    new_route = synthetic(50, 5).assign(origin="BOS", dest="DCA")
    assert model.flag(new_route)["route_duration_min"].median() == pytest.approx(1.0, abs=0.05)


def test_model_round_trips_through_storage(lake: object) -> None:
    model = forest.train(synthetic(1000, 6), date(2026, 11, 28))
    forest.save(lake, model)  # type: ignore[arg-type]
    loaded = forest.load_current(lake)  # type: ignore[arg-type]
    assert loaded is not None and loaded.trained_on == date(2026, 11, 28)
    sample = synthetic(20, 7)
    np.testing.assert_allclose(loaded.scores(sample), model.scores(sample))


def test_off_prediction_only_when_the_destination_guess_was_right(lake: object) -> None:
    from flightops.flows.track_anomalies import off_prediction
    from flightops.live.grading import daily_key

    def graded(icao24: str, guess: str, landed_in: float) -> dict[str, object]:
        return {"icao24": icao24, "first_air_time": T0, "position_time": T0, "origin": "ATL",
                "dest": guess, "actual_dest": "MCO", "latitude": 30.5, "longitude": -82.5,
                "minutes_to_landing": landed_in, "minutes_p10": 50.0, "minutes_p50": 55.0,
                "minutes_p90": 35.0, "outcome": "graded"}  # fmt: skip

    rows = [
        graded("late", "MCO", 70.0),
        graded("wrong", "TPA", 70.0),  # landed somewhere the model didn't expect
        graded("local", "ATL", 70.0) | {"actual_dest": "ATL"},  # training or sightseeing
        graded("garbled", "MCO", 70.0) | {"latitude": -53.1, "longitude": 13.4},
    ]
    airports = pd.DataFrame({"iata": ["ATL", "MCO", "TPA"], "latitude": [33.64, 28.43, 27.98],
                             "longitude": [-84.43, -81.31, -82.53]})  # fmt: skip
    lake.write_parquet(daily_key(T0.date()), pa.Table.from_pylist(rows))  # type: ignore[attr-defined]
    events = off_prediction(lake, T0.date(), airports)  # type: ignore[arg-type]
    assert [e["icao24"] for e in events] == ["late"]


def test_airports_that_hold_most_days_are_routine(lake: object) -> None:
    from flightops.live.anomalies import EVENT_SCHEMA, events_key, routine_holding

    today = T0.date()

    def holding_at(airport: str) -> dict[str, object]:
        return {"event_id": airport, "kind": "airport_holding", "subject": airport,
                "airport": airport, "severity": "medium", "first_seen": T0, "last_seen": T0,
                "runs": 1}  # fmt: skip

    for n, airports in [(1, ["PUS", "KUL"]), (2, ["PUS"]), (5, ["PUS"]), (9, ["KUL", "KUL"])]:
        rows = [holding_at(a) for a in airports]
        table = pa.Table.from_pandas(pd.DataFrame(rows, columns=EVENT_SCHEMA.names),
                                     schema=EVENT_SCHEMA, preserve_index=False)  # fmt: skip
        lake.write_parquet(events_key(today - timedelta(days=n)), table)  # type: ignore[attr-defined]
    # PUS on 3 of the previous 7 days; KUL on 1 (day 9 is outside the week)
    assert routine_holding(lake, today) == ["PUS"]  # type: ignore[arg-type]
