"""Unusual-flight flags, run every 5 minutes after the landing predictions (flows/predict_live).

Each run:
1. gathers what the rules need (models/anomaly/rules.py): the run's snapshot window and legs,
   the last hour of raw snapshots for transponder codes, the landed-flight history, normal
   airport traffic and the coverage map (both cached per tracked day);
2. turns the flags into events: a flag that was already up in the previous run (same kind and
   subject, seen in the last EVENT_GAP) extends its event; otherwise a new event starts. A plane
   circling for 40 minutes is one event to review, not eight flags.

Outputs:
- silver/anomalies_now/data.parquet: the flags up right now (the map reads it), rewritten
  every run;
- silver/anomaly_events/date=D/data.parquet: every event that started on day D, with first and
  last time seen (kept 90 days). Its event_id is what feedback refers to.
"""

import hashlib
import logging
import math
from datetime import date, datetime, timedelta

import pandas as pd
import pyarrow as pa

from flightops.features.inflight import cached_history, latest_tracked_day
from flightops.features.predep import (
    HISTORY_KEY,
    HOLIDAYS_KEY,
    bts_carriers,
    cached_traffic_normal,
)
from flightops.live.window import raw_snapshots
from flightops.models.anomaly.rules import (
    AIRPORT_HOLD_MERGE_M,
    FLAG_COLUMNS,
    HIJACK,
    HOLD_ROUTINE_DAYS,
    SQUAWK_LOOKBACK,
    THIN_SCHEDULE_HOLIDAYS,
    coverage_cells,
    detect,
)
from flightops.storage import LakeStorage, lake_key
from flightops.tracking.daily import track_points_key, tracked_flights_key

log = logging.getLogger(__name__)

NOW_KEY = lake_key("silver", "anomalies_now")
EVENT_GAP = timedelta(minutes=30)
COVERAGE_DAYS = 7
SQUAWK_COLUMNS = ["snapshot_time", "icao24", "callsign", "squawk", "on_ground", "latitude",
                  "longitude", "baro_altitude", "geo_altitude"]  # fmt: skip


_TEXT = pa.string()
_TIME = pa.timestamp("us", tz="UTC")
EVENT_SCHEMA = pa.schema(
    [("event_id", _TEXT), ("kind", _TEXT), ("subject", _TEXT), ("icao24", _TEXT),
     ("callsign", _TEXT), ("airport", _TEXT), ("latitude", pa.float64()),
     ("longitude", pa.float64()), ("altitude_m", pa.float64()), ("detail", _TEXT),
     ("severity", _TEXT), ("first_seen", _TIME), ("last_seen", _TIME), ("runs", pa.int64())]
)  # fmt: skip
NOW_SCHEMA = pa.schema(
    [f for f in EVENT_SCHEMA if f.name not in ("last_seen", "runs")] + [("flagged_at", _TIME)]
)


def _table(frame: pd.DataFrame, schema: pa.Schema) -> pa.Table:
    return pa.Table.from_pandas(frame[schema.names], schema=schema, preserve_index=False)


def events_key(day: date) -> str:
    return lake_key("silver", "anomaly_events", date=day.isoformat())


def coverage_key(latest_day: date) -> str:
    return lake_key("silver", "coverage_cells", date=latest_day.isoformat())


def cached_coverage(lake: LakeStorage, latest_day: date) -> pa.Table:
    key = coverage_key(latest_day)
    if lake.exists(key):
        return lake.read_parquet(key)
    days = [latest_day - timedelta(days=n) for n in range(COVERAGE_DAYS)]
    points = [k for k in (track_points_key(d) for d in days) if lake.exists(k)]
    legs = [k for k in (tracked_flights_key(d) for d in days) if lake.exists(k)]
    coverage = coverage_cells(
        lake.read_parquet_many(points, columns=["latitude", "longitude", "altitude_m"]),
        lake.read_parquet_many(
            legs, columns=["end_reason", "last_latitude", "last_longitude", "last_altitude_m"]
        ),
        max(len(points), 1),
    )
    lake.write_parquet(key, coverage, overwrite=True)
    return coverage


def event_id(kind: str, subject: str, first_seen: datetime) -> str:
    text = f"{kind}|{subject}|{first_seen.isoformat()}"
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def _km_apart(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)  # fmt: skip
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def update_events(
    previous: pd.DataFrame, flags: pd.DataFrame, now: datetime
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(events after this run, the current flags with their event_id and first_seen).

    `previous`: events of today and yesterday as stored. An event continues when its kind and
    subject flag again within EVENT_GAP of its last sighting. An airport_holding alarm also
    continues an open one within AIRPORT_HOLD_MERGE_M: the group is named after its busiest
    airport, which can change mid-event (Dec 24: one New York storm became a LaGuardia alarm,
    then a second one for Newark when Newark had more planes holding)."""
    events = previous.copy()
    current = []
    used: set[int] = set()
    for flag in flags.to_dict("records"):
        open_ = events[
            (events["kind"] == flag["kind"])
            & (events["last_seen"] >= now - EVENT_GAP)
            & ~events.index.isin(used)
        ] if len(events) else events  # fmt: skip
        same = open_[open_["subject"] == flag["subject"]] if len(open_) else open_
        if not len(same) and flag["kind"] == "airport_holding" and len(open_):
            near = [
                i for i, e in open_.iterrows()
                if pd.notna(e["latitude"]) and pd.notna(flag["latitude"])
                and _km_apart(e["latitude"], e["longitude"], flag["latitude"], flag["longitude"])
                <= AIRPORT_HOLD_MERGE_M / 1000
            ]  # fmt: skip
            same = open_.loc[near[:1]]
        if len(same):
            i = same.index[0]
            used.add(i)
            for column in ("subject", "airport", "latitude", "longitude", "altitude_m", "detail",
                           "severity"):  # fmt: skip
                events.at[i, column] = flag[column]
            events.at[i, "last_seen"] = now
            events.loc[i, "runs"] = events.loc[i, "runs"] + 1
            current.append(flag | {"event_id": events.at[i, "event_id"],
                                   "first_seen": events.at[i, "first_seen"]})  # fmt: skip
        else:
            new = flag | {"event_id": event_id(flag["kind"], flag["subject"], now),
                          "first_seen": now, "last_seen": now, "runs": 1}  # fmt: skip
            events = pd.concat([events, pd.DataFrame([new])], ignore_index=True)
            current.append(flag | {"event_id": new["event_id"], "first_seen": now})
    return events, pd.DataFrame(current, columns=[*FLAG_COLUMNS, "event_id", "first_seen"])


def routine_holding(lake: LakeStorage, today: date) -> list[str]:
    """Airports with an airport_holding event (any severity) on HOLD_ROUTINE_DAYS or more of
    the 7 days before `today` (rules.py: normal there, e.g. Busan's circling approach)."""
    days: dict[str, set[date]] = {}
    for n in range(1, 8):
        key = events_key(today - timedelta(days=n))
        if not lake.exists(key):
            continue
        events = lake.read_parquet(key, columns=["kind", "airport"]).to_pandas()
        for airport in events.loc[events["kind"] == "airport_holding", "airport"].dropna():
            days.setdefault(airport, set()).add(today - timedelta(days=n))
    return sorted(a for a, seen in days.items() if len(seen) >= HOLD_ROUTINE_DAYS)


def thin_schedule_days(lake: LakeStorage) -> list[date]:
    """Dates of THIN_SCHEDULE_HOLIDAYS from gold/us_holidays (rules.py: airport_slowdown)."""
    table = lake.read_parquet(HOLIDAYS_KEY).to_pandas()
    return list(table.loc[table["name"].isin(THIN_SCHEDULE_HOLIDAYS), "holiday_date"])


def run(
    lake: LakeStorage, now: datetime, positions: pa.Table, flights: pa.Table, airports: pa.Table
) -> pd.DataFrame:
    """Detect, update events, write both outputs. Returns the current flags."""
    latest = latest_tracked_day(lake)
    carriers = bts_carriers(lake.read_parquet(HISTORY_KEY))
    squawks = lake.read_parquet_many(
        raw_snapshots(lake, now - SQUAWK_LOOKBACK, now), columns=SQUAWK_COLUMNS
    )
    flags = detect(
        now=now,
        positions=positions,
        flights=flights,
        squawks=squawks,
        history=cached_history(lake, latest),
        normal=cached_traffic_normal(lake, latest, airports, carriers),
        coverage=cached_coverage(lake, latest),
        airports=airports,
        bts_carriers=carriers,
        routine_holding=routine_holding(lake, now.date()),
        holidays=thin_schedule_days(lake),
    ).to_pandas()
    hijack = squawks.filter(pa.compute.equal(squawks.column("squawk"), HIJACK))
    if hijack.num_rows:
        # not flagged (rules.py: always a transponder error so far), but worth a line in the log
        log.info("squawk %s on %d planes in the last 2.5 hours (not flagged)", HIJACK,
                 len(set(hijack.column("icao24").to_pylist())))  # fmt: skip

    days = [now.date() - timedelta(days=1), now.date()]
    stored = [
        lake.read_parquet(events_key(d)).to_pandas() for d in days if lake.exists(events_key(d))
    ]
    previous = (
        pd.concat(stored, ignore_index=True) if stored else EVENT_SCHEMA.empty_table().to_pandas()
    )
    events, current = update_events(previous, flags, now)

    for day in days:
        part = events[pd.to_datetime(events["first_seen"], utc=True).dt.date == day]
        if len(part) or lake.exists(events_key(day)):
            lake.write_parquet(events_key(day), _table(part, EVENT_SCHEMA), overwrite=True)
    current = current.assign(flagged_at=now)
    lake.write_parquet(NOW_KEY, _table(current, NOW_SCHEMA), overwrite=True)
    log.info(
        "anomalies: %d flags up (%s), %d new events",
        len(current),
        current["kind"].value_counts().to_dict() if len(current) else {},
        int((current["first_seen"] == now).sum()) if len(current) else 0,
    )
    return current
