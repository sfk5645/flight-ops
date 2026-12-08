from datetime import UTC, date, datetime, timedelta
from typing import Any

import pyarrow as pa
import pytest

from flightops.features.inflight import (
    Reference,
    build_features,
    current_moments,
    live_features,
    window_start,
)
from flightops.ingestion.opensky import SCHEMA
from flightops.tracking.daily import track_flights
from tests.unit.test_daily import AIRLINES, ATL, LGA, at, flight

BOS = (42.3656, -71.0096)
AIRPORTS = pa.table(
    {
        "iata": ["ATL", "LGA", "BOS", "XYZ"],
        "type": ["large_airport"] * 4,
        "latitude": [ATL[0], LGA[0], BOS[0], 40.0],
        "longitude": [ATL[1], LGA[1], BOS[1], -80.0],
        "elevation_ft": [1026, 21, 20, 0],
        "tz": ["America/New_York"] * 4,
    }
)
NOW = datetime(2026, 11, 9, 12, tzinfo=UTC)  # month_index 2026*12+10


def route_air(*rows: tuple[str, str, int, int, float]) -> pa.Table:
    origin, dest, month, n, total = zip(*rows, strict=True)
    return pa.table(
        {
            "origin": list(origin),
            "dest": list(dest),
            "month_index": [2026 * 12 + m - 1 for m in month],
            "n": list(n),
            "total": list(total),
        }
    )


ROUTES = route_air(("ATL", "LGA", 8, 10, 1200.0), ("ATL", "BOS", 8, 1, 150.0))


def moment(**change: Any) -> dict[str, Any]:
    row = {
        "icao24": "a00001",
        "first_air_time": NOW - timedelta(hours=1),
        "callsign": "DAL1184",
        "carrier": "DL",
        "flight_number": 1184,
        "origin": "ATL",
        "takeoff_time": NOW - timedelta(hours=1, minutes=2),
        "position_time": NOW,
        "latitude": 37.0,
        "longitude": -79.0,
        "altitude_m": 10000.0,
        "speed_ms": 220.0,
        "vertical_rate_ms": 0.0,
        "track_deg": 45.0,
    }
    return row | change


def landed(dest: str, days_ago: float, **change: Any) -> dict[str, Any]:
    took_off = NOW - timedelta(days=days_ago)
    row = {
        "callsign": "DAL1184",
        "origin": "ATL",
        "dest": dest,
        "dest_how": "seen",
        "first_air_time": took_off,
        "landing_time": took_off + timedelta(hours=2),
    }
    return row | change


HISTORY_SCHEMA = pa.Table.from_pylist([landed("LGA", 1)]).schema


def features(
    history: list[dict[str, Any]], routes: pa.Table = ROUTES, **change: Any
) -> list[dict[str, Any]]:
    return build_features(
        pa.Table.from_pylist([moment(**change)]),
        pa.Table.from_pylist(history, schema=HISTORY_SCHEMA),
        AIRPORTS,
        routes,
    ).to_pylist()


def test_expected_destination_is_the_most_frequent_recent_one() -> None:
    rows = features([landed("LGA", 2), landed("LGA", 3), landed("BOS", 1)])
    assert rows[0]["dest"] == "LGA"
    assert rows[0]["expected_dest_flights"] == 2


def test_a_tie_goes_to_the_most_recent_destination() -> None:
    assert features([landed("LGA", 3), landed("BOS", 2)])[0]["dest"] == "BOS"


@pytest.mark.parametrize(
    "ignored",
    [
        landed("BOS", 8),  # more than 7 days back
        landed("BOS", 0.05),  # landed after this flight took off
        landed("BOS", 1, origin="LGA"),  # another origin
        landed("BOS", 1, callsign="DAL99"),  # another flight
        landed("BOS", 1, dest_how="inferred_ambiguous"),  # not a sure landing
    ],
)
def test_history_that_would_not_be_known_or_does_not_match_is_ignored(
    ignored: dict[str, Any],
) -> None:
    rows = features([landed("LGA", 3), ignored, ignored])
    assert rows[0]["dest"] == "LGA"


def test_no_guess_or_a_non_bts_destination_means_no_prediction() -> None:
    assert features([]) == []
    assert features([landed("XYZ", 1)]) == []


def test_usual_air_time_uses_only_the_three_published_months() -> None:
    routes = route_air(
        ("ATL", "LGA", 6, 10, 1000.0),  # M-5
        ("ATL", "LGA", 8, 10, 1200.0),  # M-3
        ("ATL", "LGA", 9, 10, 9000.0),  # M-2: not published yet
        ("ATL", "LGA", 5, 10, 9000.0),  # M-6: too old
    )
    row = features([landed("LGA", 1)], routes)[0]
    assert row["route_air_min"] == pytest.approx(110.0)
    assert row["route_flights_3m"] == 20
    assert row["minutes_flown"] == pytest.approx(62.0)
    assert row["route_remaining_min"] == pytest.approx(48.0)
    assert row["takeoff_known"] is True


def test_time_flown_counts_from_the_first_sighting_when_takeoff_was_not_seen() -> None:
    row = features([landed("LGA", 1)], takeoff_time=None)[0]
    assert row["takeoff_known"] is False
    assert row["minutes_flown"] == pytest.approx(60.0)


def test_heading_and_direct_estimate() -> None:
    towards = features([landed("LGA", 1)], latitude=LGA[0] - 1.0, longitude=LGA[1], track_deg=0.0)
    away = features([landed("LGA", 1)], latitude=LGA[0] - 1.0, longitude=LGA[1], track_deg=180.0)
    assert towards[0]["heading_off_deg"] == pytest.approx(0.0, abs=0.01)
    assert away[0]["heading_off_deg"] == pytest.approx(180.0, abs=0.01)
    # ~111 km at 220 m/s (13.2 km/min)
    assert towards[0]["dest_distance_km"] == pytest.approx(111.2, abs=0.2)
    assert towards[0]["direct_estimate_min"] == pytest.approx(111.2 / 13.2, abs=0.05)


def snapshots(*tracks: list[dict[str, Any]], until: int) -> pa.Table:
    rows = [row for track in tracks for row in track if row["snapshot_time"] <= until]
    return pa.Table.from_pylist(rows, schema=SCHEMA)


def test_moment_is_the_newest_position_of_planes_still_flying() -> None:
    positions = snapshots(
        flight("a00001", depart=9, arrive=11),  # in the air at 10:00
        flight("b00002", depart=6, arrive=8),  # landed at 08:00
        until=at(10),
    )
    rows = current_moments(positions, track_flights(positions, AIRPORTS, AIRLINES)).to_pylist()
    assert [r["icao24"] for r in rows] == ["a00001"]
    assert rows[0]["position_time"] == datetime.fromtimestamp(at(10), UTC)
    assert (rows[0]["origin"], rows[0]["carrier"], rows[0]["flight_number"]) == ("ATL", "DL", 1184)


def test_live_history_joins_stored_days_and_newer_window_legs_without_doubles() -> None:
    latest = date(2026, 11, 8)  # silver/tracked_flights goes up to Nov 8
    assert window_start(latest) == datetime(2026, 11, 8, 12, tzinfo=UTC)
    # Nov 8 evening flight: in silver AND in the window (must count once);
    # Nov 9 morning flight: only in the window; the plane now flying left ATL at 10:00
    tracks = [
        flight("c00003", depart=-6, arrive=-4),
        flight("d00004", depart=2, arrive=4),
        flight("a00001", depart=10, arrive=12),
    ]
    positions = snapshots(*tracks, until=at(11))
    stored = pa.Table.from_pylist([landed("LGA", 1.0, first_air_time=NOW - timedelta(hours=18),
                                          landing_time=NOW - timedelta(hours=16))])  # fmt: skip
    reference = Reference(AIRPORTS, AIRLINES, ROUTES)
    rows = live_features(positions, stored, reference, latest).to_pylist()
    assert [r["icao24"] for r in rows] == ["a00001"]
    assert rows[0]["dest"] == "LGA"
    assert rows[0]["expected_dest_flights"] == 2


def test_destination_weather_is_the_latest_report_ten_minutes_old() -> None:
    import pandas as pd

    from flightops.features.inflight import DEST_WEATHER_COLUMNS, with_dest_weather

    def report(minutes_before: int, category: str, storm: bool) -> dict[str, Any]:
        return {"airport": "BOS", "observed_utc": NOW - timedelta(minutes=minutes_before),
                "visibility_mi": 1.0, "ceiling_ft": 400.0, "wind_kt": 20.0, "gust_kt": 30.0,
                "weather_codes": "TSRA" if storm else None, "flight_category": category,
                "thunderstorm": storm, "snow_or_ice": False}  # fmt: skip

    reports = pa.Table.from_pylist([
        report(200, "VFR", False),  # 3 hours before the report in use
        report(20, "IFR", True),  # the one in use
        report(5, "LIFR", False),  # too new: not published yet at the moment
    ])  # fmt: skip
    moments = pd.DataFrame({"origin": ["ATL", "ATL"], "dest": ["BOS", "LGA"],
                            "position_time": [NOW, NOW]})  # fmt: skip
    out = with_dest_weather(moments, reports)
    bos, lga = out.iloc[0], out.iloc[1]
    assert (bos["dest_wx_age_min"], bos["dest_flight_category"]) == (20, 2)
    assert (bos["dest_category_change_3h"], bool(bos["dest_thunderstorm"])) == (2, True)
    assert lga[DEST_WEATHER_COLUMNS].isna().all()  # no report there
    # no reports at all: empty columns, not an error
    assert with_dest_weather(moments, pa.table({}))[DEST_WEATHER_COLUMNS].isna().all().all()
