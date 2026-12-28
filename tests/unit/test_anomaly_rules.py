import math
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
import pyarrow as pa

from flightops.ingestion.opensky import SCHEMA
from flightops.live.anomalies import update_events
from flightops.models.anomaly.rules import detect

NOW = datetime(2026, 11, 29, 18, tzinfo=UTC)
AIRPORTS = pa.table(
    {
        "iata": ["ATL", "LGA", "BOS", "LAX", "EWR", "XLG"],
        "type": ["large_airport"] * 5 + ["small_airport"],  # XLG: a small field beside LGA
        "latitude": [33.64, 40.78, 42.37, 33.94, 40.69, 40.80],
        "longitude": [-84.43, -73.87, -71.01, -118.41, -74.17, -73.95],
        "elevation_ft": [1026.0, 21.0, 20.0, 128.0, 18.0, 10.0],
        "tz": ["America/New_York"] * 3 + ["America/Los_Angeles"] + ["America/New_York"] * 2,
    }
)
FLIGHT_FIELDS = {
    "icao24": pa.string(), "callsign": pa.string(), "airline_icao": pa.string(),
    "carrier": pa.string(), "origin": pa.string(), "origin_how": pa.string(),
    "dest": pa.string(), "dest_how": pa.string(), "end_reason": pa.string(),
    "first_air_time": pa.timestamp("us", tz="UTC"), "takeoff_time": pa.timestamp("us", tz="UTC"),
    "landing_time": pa.timestamp("us", tz="UTC"), "last_air_time": pa.timestamp("us", tz="UTC"),
    "max_altitude_m": pa.float64(), "last_latitude": pa.float64(),
    "last_longitude": pa.float64(), "last_altitude_m": pa.float64(),
    "last_vertical_rate_ms": pa.float64(), "last_speed_ms": pa.float64(), "positions": pa.int64(),
    "first_ground_time": pa.timestamp("us", tz="UTC"),
}  # fmt: skip
HISTORY = pa.schema(
    [("callsign", pa.string()), ("origin", pa.string()), ("dest", pa.string()),
     ("first_air_time", pa.timestamp("us", tz="UTC")),
     ("landing_time", pa.timestamp("us", tz="UTC"))]
)  # fmt: skip


def flight(**change: Any) -> dict[str, Any]:
    row = {"icao24": "a1", "callsign": "DAL100", "airline_icao": "DAL", "carrier": "DL",
           "origin": "ATL", "origin_how": "seen", "dest": "BOS", "dest_how": "seen",
           "end_reason": "landing_seen", "first_air_time": NOW - timedelta(hours=3),
           "takeoff_time": NOW - timedelta(hours=3), "landing_time": NOW - timedelta(hours=1),
           "last_air_time": NOW - timedelta(hours=1), "max_altitude_m": 11000.0,
           "last_latitude": 42.3, "last_longitude": -71.0, "last_altitude_m": 300.0,
           "positions": 30, "first_ground_time": NOW - timedelta(minutes=58),
           "last_speed_ms": 70.0}  # fmt: skip
    return row | change


def usual(dest: str, days_ago: int) -> dict[str, Any]:
    took_off = NOW - timedelta(days=days_ago)
    return {"callsign": "DAL100", "origin": "ATL", "dest": dest, "first_air_time": took_off,
            "landing_time": took_off + timedelta(hours=2)}  # fmt: skip


def squawk_rows(icao24: str, codes: list[str]) -> list[dict[str, Any]]:
    """One row per snapshot (5 minutes apart, the last one at NOW)."""
    start = NOW - timedelta(minutes=5 * (len(codes) - 1))
    return [{"snapshot_time": int((start + timedelta(minutes=5 * i)).timestamp()),
             "icao24": icao24, "callsign": "X1", "squawk": code, "on_ground": False,
             "latitude": 40.0, "longitude": -80.0, "baro_altitude": 9000.0,
             "geo_altitude": None} for i, code in enumerate(codes)]  # fmt: skip


def run(
    flights: list[dict[str, Any]] = (),  # type: ignore[assignment]
    history: list[dict[str, Any]] = (),  # type: ignore[assignment]
    squawks: list[dict[str, Any]] = (),  # type: ignore[assignment]
    normal_deps: dict[str, float] | None = None,
    positions: list[dict[str, Any]] = (),  # type: ignore[assignment]
    covered: tuple[int, int] = (0, 0),
    normal_arrs: dict[str, float] | None = None,
    routine_holding: list[str] | None = None,
    holidays: list[Any] | None = None,
) -> pd.DataFrame:
    squawk_schema = pa.schema([f for f in SCHEMA if f.name in (
        "snapshot_time", "icao24", "callsign", "squawk", "on_ground", "latitude", "longitude",
        "baro_altitude", "geo_altitude")])  # fmt: skip
    deps = normal_deps or {"ATL": 0.0}
    arrs = [(normal_arrs or {}).get(a, 0.0) for a in deps]
    normal = pa.table({"airport": list(deps), "weekday_local": [7] * len(deps),
                       "hour_local": [13] * len(deps), "deps_3h_normal": list(deps.values()),
                       "arrs_3h_normal": arrs})  # fmt: skip
    return detect(
        now=NOW,
        positions=pa.Table.from_pylist(list(positions), schema=SCHEMA),
        flights=pa.Table.from_pylist(list(flights), schema=pa.schema(FLIGHT_FIELDS)),
        squawks=pa.Table.from_pylist(list(squawks), schema=squawk_schema),
        history=pa.Table.from_pylist(list(history), schema=HISTORY),
        normal=normal,
        coverage=pa.table(
            {
                "lat_cell": [covered[0]],
                "lon_cell": [covered[1]],
                "points_per_day": [500.0],
                "vanished_per_day": [0.0],
            }
        ),  # fmt: skip
        airports=AIRPORTS,
        bts_carriers=["DL"],
        routine_holding=routine_holding,
        holidays=holidays,
    ).to_pandas()


def test_steady_emergency_code_is_flagged_garbled_codes_are_not() -> None:
    flags = run(squawks=[
        *squawk_rows("steady", ["2201"] * 10 + ["7700", "7700"]),
        *squawk_rows("garbled", ["3371", "7123", "7334", "1200", "6670", "7700", "7700"]),
        *squawk_rows("once", ["2201"] * 10 + ["7700"]),
    ])  # fmt: skip
    assert flags["icao24"].tolist() == ["steady"]
    assert flags["detail"].iloc[0] == "squawk 7700 (emergency)"
    # recorded, not an alarm: emergency planes almost always carry on normally (Dec 8 review)
    assert flags["severity"].iloc[0] == "info"


def test_hijack_code_is_not_flagged() -> None:
    # 7500 has only ever been a transponder error in our data (logged by the live job instead)
    assert run(squawks=squawk_rows("a1", ["2201"] * 10 + ["7500", "7500"])).empty


def test_landing_somewhere_new_near_the_usual_destination_is_a_diversion() -> None:
    history = [usual("LGA", d) for d in (1, 2, 3)]
    flags = run([flight(dest="BOS")], history)  # BOS is ~300 km from LGA
    assert flags[["kind", "airport", "severity"]].values.tolist() == [["diversion", "BOS", "high"]]
    # an airport it flew to during the week is a routine, not a diversion
    assert run([flight(dest="BOS")], [*history, usual("BOS", 4)]).empty
    # far from the usual destination: usually the airline flying the number on a new route
    assert run([flight(dest="LAX", last_latitude=33.9, last_longitude=-118.4)], history).empty


def test_a_weekly_routing_is_not_a_diversion() -> None:
    # Dec 13 review: a Saturday-only routing left 11 minutes later than the week before
    history = [usual("LGA", d) for d in (1, 2, 3)]
    took_off = NOW - timedelta(hours=3, days=7, minutes=11)
    last_week = {"callsign": "DAL100", "origin": "ATL", "dest": "BOS", "first_air_time": took_off,
                 "landing_time": took_off + timedelta(hours=2)}  # fmt: skip
    assert run([flight(dest="BOS")], [*history, last_week]).empty
    # but not a whole day earlier: that's 8 days, outside the week
    older = last_week | {"first_air_time": took_off - timedelta(days=1),
                         "landing_time": took_off - timedelta(hours=22)}  # fmt: skip
    assert run([flight(dest="BOS")], [*history, older])["kind"].tolist() == ["diversion"]
    # a return a week after another return is still a return
    came_back = last_week | {"dest": "ATL"}
    back = flight(dest="ATL", last_latitude=33.6, last_longitude=-84.4)
    assert run([back], [*history, came_back])["kind"].tolist() == ["return"]


def test_ground_blips_and_guessed_origins_are_not_diversions() -> None:
    history = [usual("LGA", d) for d in (1, 2, 3)]
    blip = flight(dest="ATL", landing_time=NOW - timedelta(hours=2, minutes=58))
    guessed = flight(icao24="a2", origin_how="previous_leg")
    assert run([blip, guessed], history).empty


def test_glitched_landings_are_not_diversions() -> None:
    history = [usual("LGA", d) for d in (1, 2, 3)]
    # one garbled airborne report from a plane that never left the gate
    ghost = flight(dest="ATL", positions=1)
    # "on the ground" 4 minutes after a report at cruise height
    dropped = flight(icao24="a2", last_altitude_m=10_000.0, last_air_time=NOW - timedelta(hours=1),
                     first_ground_time=NOW - timedelta(minutes=56))  # fmt: skip
    # a small field 7 km from the usual airport: the same landing under the wrong name
    renamed = flight(icao24="a3", dest="XLG")
    # parked at the gate: three garbled reports at cruise height, all at 0 m/s (Dec 10)
    parked = flight(icao24="a4", dest="ATL", last_altitude_m=0.0, last_speed_ms=0.0)
    assert run([ghost, dropped, renamed, parked], history).empty


def test_a_diversion_says_when_the_plane_squawked_first() -> None:
    history = [usual("LGA", d) for d in (1, 2, 3)]
    codes = squawk_rows("a1", ["2201", "7700", "7700", "2201"])
    flags = run([flight(dest="BOS")], history, squawks=codes)
    diversion = flags[flags["kind"] == "diversion"]
    assert diversion["detail"].iloc[0].endswith(", after squawking 7700")


def test_signal_lost_only_after_an_hour_missing() -> None:
    def lost(minutes: int) -> dict[str, Any]:
        gone = NOW - timedelta(minutes=minutes)
        return flight(icao24=f"m{minutes}", end_reason="vanished", dest=None, dest_how=None,
                      landing_time=None, last_air_time=gone, last_latitude=38.5,
                      last_longitude=-95.5, last_altitude_m=11000.0)  # fmt: skip

    flags = run([lost(30), lost(70), lost(100)], covered=(38, -96))
    assert flags[["kind", "icao24"]].values.tolist() == [["signal_lost", "m70"]]
    # no warning sign before it vanished: recorded, not an alarm
    assert flags["severity"].tolist() == ["info"]


def test_signal_lost_is_an_alarm_after_a_warning_sign() -> None:
    gone = NOW - timedelta(minutes=70)
    lost = {"end_reason": "vanished", "dest": None, "dest_how": None, "landing_time": None,
            "last_air_time": gone, "last_latitude": 38.5, "last_longitude": -95.5,
            "last_altitude_m": 11000.0}  # fmt: skip
    diving = flight(icao24="dive", last_vertical_rate_ms=-35.0, **lost)
    squawked = flight(icao24="sq", **lost)
    codes = [{**row, "icao24": "sq", "snapshot_time": row["snapshot_time"] - 75 * 60}
             for row in squawk_rows("sq", ["2201", "7700", "7700"])]  # fmt: skip
    flags = run([diving, squawked], squawks=codes, covered=(38, -96)).sort_values("icao24")
    assert flags[["icao24", "severity"]].values.tolist() == [["dive", "high"], ["sq", "high"]]
    assert flags["detail"].str.contains("descending at 35 m/s|after squawking 7700").all()


def circling(icao24: str, lat: float = 40.9, lon: float = -73.9) -> list[dict[str, Any]]:
    """Eight positions 5 minutes apart on a 5 km circle (near LGA by default), at 3,000 m and
    120 m/s."""
    rows = []
    for i in range(8):
        t = int((NOW - timedelta(minutes=5 * (7 - i))).timestamp())
        angle = i * math.pi / 4
        rows.append({"snapshot_time": t, "time_position": t, "last_contact": t, "icao24": icao24,
                     "callsign": "DAL100", "latitude": lat + 0.045 * math.sin(angle),
                     "longitude": lon + 0.06 * math.cos(angle), "baro_altitude": 3000.0,
                     "geo_altitude": 3000.0, "on_ground": False, "velocity": 120.0,
                     "true_track": 0.0, "vertical_rate": 0.0})  # fmt: skip
    return rows


def test_holding_is_recorded_unless_the_callsign_flies_loops() -> None:
    airborne = flight(end_reason="still_flying", dest=None, dest_how=None, landing_time=None)
    flags = run([airborne], positions=circling("a1"))
    assert flags[["kind", "airport", "severity"]].values.tolist() == [["holding", "LGA", "info"]]
    # not a real airline (no carrier for the prefix): military, school, survey
    assert run([airborne | {"carrier": None}], positions=circling("a1")).empty
    # a callsign whose flights land where they took off (flight school, survey) circles by design
    days = [NOW - timedelta(days=d) for d in (1, 2)]
    loops = [{"callsign": "DAL100", "origin": "LGA", "dest": "LGA", "first_air_time": t,
              "landing_time": t + timedelta(hours=1)} for t in days]  # fmt: skip
    assert run([airborne], history=loops, positions=circling("a1")).empty


def test_holding_is_named_after_where_the_plane_is_going() -> None:
    # Dec 13 review: planes queueing for Newark circled nearer Philadelphia and were named PHL
    airborne = flight(end_reason="still_flying", dest=None, dest_how=None, landing_time=None)
    days = [NOW - timedelta(days=d) for d in (1, 2)]

    def went_to(dest: str) -> list[dict[str, Any]]:
        return [{"callsign": "DAL100", "origin": "ATL", "dest": dest, "first_air_time": t,
                 "landing_time": t + timedelta(hours=2)} for t in days]  # fmt: skip

    named = run([airborne], history=went_to("EWR"), positions=circling("a1"))
    assert named["airport"].tolist() == ["EWR"]  # circling beside LGA, 27 km from EWR
    # a usual destination far away (LAX): en-route holding, named after the nearest airport
    assert run([airborne], history=went_to("LAX"), positions=circling("a1"))[
        "airport"
    ].tolist() == ["LGA"]


def test_airport_slowdown_needs_a_working_network() -> None:
    # Sunday 13:00 local (18:00 UTC): ATL normally 20 takeoffs in 3 hours, now 2; the rest
    # of the network normal
    def takeoffs(airport: str, n: int) -> list[dict[str, Any]]:
        return [flight(icao24=f"{airport}{i}", origin=airport,
                       takeoff_time=NOW - timedelta(hours=2),
                       first_air_time=NOW - timedelta(hours=2)) for i in range(n)]  # fmt: skip

    normal = {"ATL": 20.0, "LGA": 20.0, "BOS": 20.0, "LAX": 20.0}
    busy = [*takeoffs("LGA", 20), *takeoffs("BOS", 20), *takeoffs("LAX", 20)]
    flags = run([*takeoffs("ATL", 2), *busy], normal_deps=normal)
    assert flags[["kind", "airport"]].values.tolist() == [["airport_slowdown", "ATL"]]
    assert flags["detail"].iloc[0] == "2 takeoffs in the last 3 hours, normally 20"
    # everything quiet at once means our data stopped, not the airports
    assert run(takeoffs("ATL", 2), normal_deps=normal).empty
    # no landings seen either (normally 20): we can't see the airport, a coverage gap
    assert run([*takeoffs("ATL", 2), *busy], normal_deps=normal, normal_arrs={"ATL": 20.0}).empty
    # on Christmas Day a thin schedule is planned: recorded, not an alarm (Dec 27 review)
    holiday = run([*takeoffs("ATL", 2), *busy], normal_deps=normal, holidays=[NOW.date()])
    assert holiday[["kind", "severity"]].values.tolist() == [["airport_slowdown", "info"]]
    assert holiday["detail"].iloc[0].endswith("on a holiday (thin schedule)")


def test_events_continue_while_flagged_and_restart_after_a_gap() -> None:
    flag = pd.DataFrame([{"kind": "holding", "subject": "a1", "icao24": "a1", "callsign": "X",
                          "airport": None, "latitude": 1.0, "longitude": 2.0,
                          "altitude_m": 3.0, "detail": "d", "severity": "medium"}])  # fmt: skip
    empty = pd.DataFrame(columns=[*flag.columns, "event_id", "first_seen", "last_seen", "runs"])
    events, current = update_events(empty, flag, NOW)
    later, current2 = update_events(events, flag, NOW + timedelta(minutes=5))
    assert len(later) == 1 and later["runs"].iloc[0] == 2
    assert current2["event_id"].iloc[0] == current["event_id"].iloc[0]
    much_later, _ = update_events(later, flag, NOW + timedelta(hours=2))
    assert len(much_later) == 2


def test_a_holding_alarm_continues_when_its_busiest_airport_changes() -> None:
    # Dec 24: one New York storm was named LGA, then EWR (27 km away) once EWR had more planes
    def holding(airport: str, lat: float, lon: float) -> pd.DataFrame:
        return pd.DataFrame([{"kind": "airport_holding", "subject": airport, "icao24": None,
                              "callsign": None, "airport": airport, "latitude": lat,
                              "longitude": lon, "altitude_m": None, "detail": airport,
                              "severity": "high"}])  # fmt: skip

    empty = pd.DataFrame(columns=[*holding("LGA", 0, 0).columns, "event_id", "first_seen",
                                  "last_seen", "runs"])  # fmt: skip
    events, first = update_events(empty, holding("LGA", 40.78, -73.87), NOW)
    events, later = update_events(events, holding("EWR", 40.69, -74.17), NOW + timedelta(minutes=5))
    assert len(events) == 1 and later["event_id"].iloc[0] == first["event_id"].iloc[0]
    assert events[["airport", "runs"]].values.tolist() == [["EWR", 2]]
    # a holding alarm far away (Boston, ~300 km) is its own event
    events, _ = update_events(events, holding("BOS", 42.37, -71.01), NOW + timedelta(minutes=10))
    assert len(events) == 2


def test_three_airline_planes_holding_at_one_airport_is_an_alarm() -> None:
    planes = [f"h{i}" for i in range(3)]
    flights = [flight(icao24=p, callsign=f"DAL{i}", end_reason="still_flying", dest=None,
                      dest_how=None, landing_time=None) for i, p in enumerate(planes)]  # fmt: skip
    positions = [row for p in planes for row in circling(p)]
    flags = run(flights, positions=positions)
    alarm = flags[flags["kind"] == "airport_holding"]
    assert alarm[["airport", "severity"]].values.tolist() == [["LGA", "medium"]]
    assert alarm["detail"].iloc[0] == "3 airline planes holding near LGA (DAL0, DAL1, DAL2)"
    assert (flags[flags["kind"] == "holding"]["severity"] == "info").all()
    # two planes: routine, no airport alarm
    assert "airport_holding" not in run(flights[:2], positions=positions[:16])["kind"].tolist()
    # an airport where this happens most days (Busan's circling approach): recorded only
    routine = run(flights, positions=positions, routine_holding=["LGA"])
    assert routine.loc[routine["kind"] == "airport_holding", "severity"].tolist() == ["info"]


def test_holding_groups_at_nearby_airports_are_one_alarm() -> None:
    # two planes holding near LGA and one near EWR (27 km away): one queue, one alarm
    planes = {"h0": (40.9, -73.9), "h1": (40.9, -73.9), "h2": (40.6, -74.3)}
    flights = [flight(icao24=p, callsign=f"DAL{i}", end_reason="still_flying", dest=None,
                      dest_how=None, landing_time=None) for i, p in enumerate(planes)]  # fmt: skip
    positions = [row for p, (lat, lon) in planes.items() for row in circling(p, lat, lon)]
    flags = run(flights, positions=positions)
    assert sorted(flags.loc[flags["kind"] == "holding", "airport"]) == ["EWR", "LGA", "LGA"]
    alarm = flags[flags["kind"] == "airport_holding"]
    assert alarm["detail"].tolist() == [
        "3 airline planes holding near LGA (and nearby EWR) (DAL0, DAL1, DAL2)"
    ]
