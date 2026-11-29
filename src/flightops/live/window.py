"""The snapshots a live run needs, read cheaply.

A live in-flight run needs 1.5 to 2.5 days of 5-minute snapshots (see
features.inflight.window_start): up to ~700 small files. Reading them all every 5 minutes would
be ~6M R2 reads a month, most of R2's free 10M. So each finished hour is bundled once into one
file, bronze/opensky_hourly/date=D/HH.parquet (the same rows and columns as its snapshots,
nothing changed), and a run reads ~60 hourly files plus the raw snapshots of the hour or so
not bundled yet.

An hour is bundled by the first run that needs it once a snapshot SETTLE past the hour's end
exists: runs never overlap (the workflow's concurrency group), so by then every snapshot of
that hour has been stored. Re-bundling an hour rebuilds the same file.
"""

import logging
from datetime import UTC, datetime, timedelta

import pyarrow as pa
import pyarrow.compute as pc

from flightops.ingestion.opensky import DATASET
from flightops.storage import LakeStorage, lake_key
from flightops.tracking.segments import POSITION_COLUMNS

log = logging.getLogger(__name__)

HOURLY = "opensky_hourly"
SETTLE = timedelta(minutes=10)
HOUR = timedelta(hours=1)


def hour_key(hour: datetime) -> str:
    return lake_key("bronze", HOURLY, f"{hour:%H}.parquet", date=hour.date().isoformat())


def snapshot_time(key: str) -> datetime:
    """bronze/opensky_states/date=2026-11-09/1794182425.parquet -> its time"""
    return datetime.fromtimestamp(int(key.rsplit("/", 1)[1].removesuffix(".parquet")), UTC)


def _days(start: datetime, end: datetime) -> list[str]:
    days, day = [], start.date()
    while day <= end.date():
        days.append(day.isoformat())
        day += timedelta(days=1)
    return days


def raw_snapshots(lake: LakeStorage, start: datetime, end: datetime) -> list[str]:
    """Raw snapshot keys with start <= time <= end, oldest first."""
    keys = [
        key
        for day in _days(start, end)
        for key in lake.list_keys(f"bronze/{DATASET}/date={day}/")
        if start <= snapshot_time(key) <= end
    ]
    return sorted(keys, key=snapshot_time)


def latest_snapshot(lake: LakeStorage, now: datetime) -> datetime:
    """Time of the newest raw snapshot stored by `now` (looks back one day)."""
    keys = raw_snapshots(lake, now - timedelta(days=1), now)
    if not keys:
        raise FileNotFoundError(f"no snapshots in the day before {now}")
    return snapshot_time(keys[-1])


def window_positions(lake: LakeStorage, start: datetime, end: datetime) -> pa.Table:
    """Every snapshot row with start <= snapshot_time <= end (POSITION_COLUMNS), from hourly
    bundles where the hour is finished and raw snapshots for the rest."""
    first_hour = start.replace(minute=0, second=0, microsecond=0)
    raw = raw_snapshots(lake, first_hour, end)
    bundled = {
        key
        for day in _days(first_hour, end)
        for key in lake.list_keys(f"bronze/{HOURLY}/date={day}/")
    }

    keys: list[str] = []
    hour = first_hour
    while hour <= end:
        in_hour = [key for key in raw if hour <= snapshot_time(key) < hour + HOUR]
        if hour + HOUR + SETTLE > end:  # not finished (or too recent to trust): raw files
            keys += in_hour
        elif hour_key(hour) in bundled:
            keys.append(hour_key(hour))
        elif in_hour:
            lake.write_parquet(
                hour_key(hour), lake.read_parquet_many(in_hour, columns=POSITION_COLUMNS),
                overwrite=True,
            )  # fmt: skip
            log.info("bundled %d snapshots into %s", len(in_hour), hour_key(hour))
            keys.append(hour_key(hour))
        hour += HOUR

    positions = lake.read_parquet_many(keys, columns=POSITION_COLUMNS)
    times = positions.column("snapshot_time")
    keep = pc.and_(
        pc.greater_equal(times, int(start.timestamp())), pc.less_equal(times, int(end.timestamp()))
    )
    return positions.filter(keep)
