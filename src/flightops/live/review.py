"""A review batch of unusual-flight events, with each plane's path, for the owner to judge.

flows/review_sample.py picks up to `per_kind` events of each kind that haven't been reviewed
yet, reads the plane's positions around each one from the hourly snapshot bundles (kept 4
days, so only recent events have a path) and writes the batch to a local JSON file. The local
API serves it with a map page (/review) whose buttons save verdicts through the feedback
endpoint. The file holds aircraft identifiers, so it stays on the laptop (gitignored), never
published.

How much path to show depends on the kind, chosen so the reviewer can see what happened
afterwards (hindsight is the point of a review):
- holding, emergency: an hour before the flag to 45 minutes after it ended;
- signal_lost: from 2 hours before to 3 hours after (did the plane come back?);
- diversion, return, unusual_track, off_prediction: the whole flight, from takeoff (the time
  in the subject, icao24@YYYYmmddHHMM) to its first time back on the ground;
- airport_slowdown: no path (it is about an airport).
"""

import hashlib
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from flightops.live.window import window_positions
from flightops.models.anomaly.rules import ALARM_SEVERITIES
from flightops.storage import LakeStorage

AROUND = {
    "holding": (timedelta(hours=1), timedelta(minutes=45)),
    "emergency": (timedelta(hours=1), timedelta(minutes=45)),
    "signal_lost": (timedelta(hours=2), timedelta(hours=3)),
}
WHOLE_FLIGHT = {"diversion", "return", "unusual_track", "off_prediction"}
LONGEST_FLIGHT = timedelta(hours=8)  # cap on how far after takeoff to read
HOUR = timedelta(hours=1)


def sample(
    events: pd.DataFrame, reviewed: set[str], since: datetime, per_kind: int
) -> pd.DataFrame:
    """Up to per_kind unreviewed alarms (not info records) of each kind first seen at or after
    `since`, picked by
    a hash of the event id (a fixed, unbiased choice: re-running gives the same batch)."""
    pool = events[
        (pd.to_datetime(events["first_seen"], utc=True) >= since)
        & ~events["event_id"].isin(reviewed)
        & events["severity"].isin(ALARM_SEVERITIES)
    ].drop_duplicates("event_id")
    order = pool["event_id"].map(lambda e: hashlib.sha1(e.encode()).hexdigest())
    picked = pool.assign(_order=order).sort_values("_order").groupby("kind").head(per_kind)
    return picked.drop(columns="_order").sort_values(["kind", "first_seen"])


def takeoff_time(subject: str) -> datetime | None:
    """icao24@202612031425 -> 2026-12-03 14:25 UTC (None for subjects without a time)."""
    _, _, stamp = subject.partition("@")
    if len(stamp) != 12:
        return None
    return datetime.strptime(stamp, "%Y%m%d%H%M").replace(tzinfo=UTC)


def path_window(event: dict[Any, Any]) -> tuple[datetime, datetime] | None:
    kind = str(event["kind"])
    first = pd.Timestamp(event["first_seen"]).to_pydatetime()
    last = pd.Timestamp(event["last_seen"]).to_pydatetime()
    if kind in AROUND:
        before, after = AROUND[kind]
        return first - before, last + after
    if kind in WHOLE_FLIGHT:
        start = takeoff_time(str(event["subject"]))
        if start is None:
            return None
        return start - timedelta(minutes=10), max(last, start + LONGEST_FLIGHT)
    return None


def trim_to_flight(points: pd.DataFrame) -> pd.DataFrame:
    """Positions up to the plane's first time back on the ground after being airborne."""
    airborne = ~points["on_ground"].fillna(False).astype(bool)
    if not airborne.any():
        return points
    after = points.index[airborne.cummax() & ~airborne]
    return points.loc[: after[0]] if len(after) else points


def paths(lake: LakeStorage, events: pd.DataFrame, now: datetime) -> dict[str, list[list[float]]]:
    """event_id -> [[lat, lon, altitude_m, unix time], ...] (one row per real position),
    reading only the hours some path covers, each once."""
    windows = {}
    for event in events.to_dict("records"):
        window = path_window(event) if event["icao24"] else None
        if window:
            windows[event["event_id"]] = (event, window[0], min(window[1], now))
    if not windows:
        return {}
    planes = pa.array(sorted({str(e["icao24"]) for e, _, _ in windows.values()}))
    hours: set[datetime] = set()
    for _, first, last in windows.values():
        hour = first.replace(minute=0, second=0, microsecond=0)
        while hour <= last:
            hours.add(hour)
            hour += HOUR

    parts = []
    for hour in sorted(hours):
        try:
            table = window_positions(lake, hour, hour + HOUR - timedelta(seconds=1))
        except (FileNotFoundError, pa.ArrowInvalid):  # hour pruned (kept 4 days) or not yet written
            continue
        if table.num_rows:
            parts.append(table.filter(pc.is_in(table.column("icao24"), planes)).to_pandas())
    if not parts:
        return {}
    positions = (
        pd.concat(parts, ignore_index=True)
        .dropna(subset=["time_position", "latitude", "longitude"])
        .drop_duplicates(["icao24", "time_position"])
        .sort_values(["icao24", "time_position"])
    )

    out = {}
    for event_id, (event, first, last) in windows.items():
        mine = positions[
            (positions["icao24"] == event["icao24"])
            & (positions["time_position"] >= first.timestamp())
            & (positions["time_position"] <= last.timestamp())
        ].reset_index(drop=True)
        if event["kind"] in WHOLE_FLIGHT:
            mine = trim_to_flight(mine)
        altitude = mine["baro_altitude"].fillna(mine["geo_altitude"]).fillna(0)
        out[event_id] = [
            [round(lat, 4), round(lon, 4), round(alt), int(t)]
            for lat, lon, alt, t in zip(
                mine["latitude"], mine["longitude"], altitude, mine["time_position"], strict=True
            )
        ]
    return out
