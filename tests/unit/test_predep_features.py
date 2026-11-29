import pyarrow as pa
import pytest

from flightops.features.predep import history_inputs

M = 2026 * 12 + 11 - 1  # November 2026: published months are Jun (M-5) .. Aug (M-3)


def totals(kind: str, month: int, n: int, total: float, late15: int, **key: object) -> dict:
    row = dict.fromkeys(["carrier", "flight_number", "origin", "dest", "hour_local"])
    row |= {"kind": kind, "month_index": month, "n": n, "total": total, "late15": late15}
    return row | key


HISTORY = pa.Table.from_pylist(
    [
        totals("route", M - 3, 100, 1000.0, 20, origin="ATL", dest="LGA"),  # Aug: avg 10
        totals("route", M - 5, 100, 3000.0, 40, origin="ATL", dest="LGA"),  # Jun: avg 30
        totals("route", M - 2, 100, 9000.0, 90, origin="ATL", dest="LGA"),  # Sep: not published
        totals("route", M - 6, 100, 9000.0, 90, origin="ATL", dest="LGA"),  # May: too old
        totals("carrier", M - 4, 10, 50.0, 1, carrier="DL"),
        totals("origin_hour", M - 3, 4, 40.0, 1, origin="ATL", hour_local=9),
        totals("origin_hour", M - 3, 4, 99.0, 4, origin="ATL", hour_local=10),
    ]
)


def test_history_uses_only_published_months_with_training_rounding() -> None:
    flights = pa.Table.from_pylist(
        [
            {
                "carrier": "DL",
                "flight_number": 1184,
                "origin": "ATL",
                "dest": "LGA",
                "sched_dep_hour_local": 9,
                "sched_arr_hour_local": 11,
                "month_index": M,
            }
        ]  # fmt: skip
    )
    row = history_inputs(flights, HISTORY).to_pylist()[0]
    assert row["route_flights_3m"] == 200
    assert row["route_delay_1m"] == pytest.approx(10.0)
    assert row["route_delay_3m"] == pytest.approx(20.0)
    assert row["route_late15_3m"] == pytest.approx(0.3)
    assert row["carrier_delay_1m"] is None  # no flights in the newest published month
    assert row["carrier_delay_3m"] == pytest.approx(5.0)
    assert row["origin_hour_dep_delay_3m"] == pytest.approx(10.0)  # 09:00, not 10:00
    assert row["flight_flights_3m"] is None and row["dest_hour_arr_delay_3m"] is None


# --- traffic, today's lateness and the inbound aircraft, from tracked legs ---

from datetime import UTC, date, datetime, timedelta  # noqa: E402

from flightops.features.predep import tracking_inputs, traffic_normal  # noqa: E402

DAY = date(2026, 11, 29)  # a Sunday
SCHED = datetime(2026, 11, 29, 18, tzinfo=UTC)  # 13:00 in Atlanta
P = SCHED - timedelta(hours=1)  # prediction hour 17:00 UTC: window 14:00-17:00 UTC
TZ = "America/New_York"
AIRPORTS = pa.table({"iata": ["ATL", "LGA", "BOS"], "tz": [TZ] * 3})
REFERENCE = pa.Table.from_pylist(
    [
        totals("carrier", M - 3, 10, 0.0, 0, carrier="DL"),
        totals("air_time", M - 3, 10, 1000.0, 0, origin="BOS", dest="ATL"),  # 100 min
        totals("taxi_in", M - 3, 10, 100.0, 0, dest="ATL"),  # 10 min
    ]
)


def leg(icao24: str, number: int, origin: str, dest: str, takeoff: datetime,
        landing: datetime | None) -> dict:  # fmt: skip
    return {"icao24": icao24, "callsign": f"DAL{number}", "carrier": "DL",
            "flight_number": number, "origin": origin, "dest": dest,
            "dest_how": "seen" if landing else None, "first_air_time": takeoff,
            "takeoff_time": takeoff, "landing_time": landing}  # fmt: skip


def week_of_rotations(inbound_today: bool) -> list[dict]:
    """DL99 BOS->ATL then DL100 ATL->LGA with the same plane, the 7 days before; today DL99
    (optionally) took off 14:30 and landed 16:10; three DL5xx ATL departures in the window,
    10 minutes later than on the previous days."""
    legs = []
    for back in range(1, 8):
        shift = timedelta(days=back)
        plane = f"p{back}"
        legs.append(leg(plane, 99, "BOS", "ATL", SCHED - shift - timedelta(hours=3, minutes=30),
                        SCHED - shift - timedelta(hours=2)))  # fmt: skip
        legs.append(leg(plane, 100, "ATL", "LGA", SCHED - shift + timedelta(minutes=10),
                        SCHED - shift + timedelta(hours=2)))  # fmt: skip
        for n, minute in ((501, 20), (502, 60), (503, 140)):
            t = datetime(2026, 11, 29, 14, tzinfo=UTC) - shift + timedelta(minutes=minute)
            legs.append(leg(f"q{n}{back}", n, "ATL", "BOS", t, t + timedelta(hours=2)))
    for n, minute in ((501, 30), (502, 70), (503, 150)):
        t = datetime(2026, 11, 29, 14, tzinfo=UTC) + timedelta(minutes=minute)
        legs.append(leg(f"q{n}", n, "ATL", "BOS", t, t + timedelta(hours=2)))
    if inbound_today:
        legs.append(leg("today", 99, "BOS", "ATL", datetime(2026, 11, 29, 14, 30, tzinfo=UTC),
                        datetime(2026, 11, 29, 16, 10, tzinfo=UTC)))  # fmt: skip
    return legs


TARGET = pa.Table.from_pylist(
    [
        {
            "carrier": "DL",
            "flight_number": 100,
            "origin": "ATL",
            "dest": "LGA",
            "sched_dep_utc": SCHED,
            "prediction_time": P,
            "flight_date": DAY,
            "month_index": M,
        }
    ]  # fmt: skip
)
# 6 takeoffs is normal for ATL in the 3 hours before noon (local) on a Sunday
NORMAL = pa.Table.from_pylist(
    [
        {
            "airport": "ATL",
            "weekday_local": 7,
            "hour_local": 12,
            "deps_3h_normal": 6.0,
            "arrs_3h_normal": 2.0,
            "hours": 4,
        }
    ]  # fmt: skip
)


def tracked(inbound_today: bool = True) -> dict:
    legs = pa.Table.from_pylist(week_of_rotations(inbound_today))
    return tracking_inputs(TARGET, legs, NORMAL, REFERENCE, AIRPORTS).to_pylist()[0]


def test_traffic_and_lateness_in_the_three_hours_before_the_prediction_hour() -> None:
    row = tracked()
    assert row["origin_deps_3h"] == 3
    assert row["origin_deps_3h_ratio"] == pytest.approx(0.5)
    assert row["origin_dep_late_3h"] == pytest.approx(10.0)  # 10 min later than usual
    assert row["origin_dep_late15_3h"] == pytest.approx(0.0)
    # airline-wide: also the inbound DL99, on time at 14:30 BOS: (10 + 10 + 10 + 0) / 4
    assert row["carrier_dep_late_3h"] == pytest.approx(7.5)


def test_inbound_landed_gives_the_turn_buffer() -> None:
    row = tracked()
    assert (row["inbound_status"], row["inbound_days_same"]) == ("landed", 7)
    # departs 18:00, landed 16:10, 10 min taxi-in: 100 minutes to spare
    assert row["inbound_buffer_min"] == 100


def test_inbound_not_seen_by_prediction_time() -> None:
    row = tracked(inbound_today=False)
    assert row["inbound_status"] == "not_seen"
    # earliest landing: now (17:00) + 100 min air time = 18:40, + 10 taxi -> 50 minutes late
    assert row["inbound_buffer_min"] == -50


def test_normal_traffic_averages_the_same_local_weekday_and_hour() -> None:
    legs = pa.Table.from_pylist(week_of_rotations(True))
    normal = traffic_normal(legs, AIRPORTS, ["DL"], DAY - timedelta(days=7), DAY).to_pylist()
    atl = {(r["weekday_local"], r["hour_local"]): r for r in normal if r["airport"] == "ATL"}
    # Sunday noon local: the 3 DL5xx takeoffs fall 09:00-12:00 local on Nov 22 and Nov 29
    assert atl[(7, 12)]["deps_3h_normal"] == pytest.approx(3.0)
