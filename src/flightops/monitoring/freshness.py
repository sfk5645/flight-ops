"""Is data still flowing? Checks run hourly by flows/watchdog.py, which fails (and so makes
GitHub email the owner) when any check fails.

The 5-minute job can't report its own death, and the daily job's optional steps (grading,
unusual-path flags, drift) are allowed to fail without failing the job: without this, a stopped
pipeline is only noticed when someone happens to look. So every check looks at what a step
*wrote*, not at whether a job ran:

- every 5 minutes (snapshot -> predictions -> flags, and live weather): the newest file is
  under FIVE_MINUTE_MAX_AGE old. A run sometimes misses (cron-job.org or GitHub hiccups), so
  the limit allows a few missed runs before alarming.
- daily (~20:00 UTC, for the day before): the expected day's files exist. Before
  DAILY_READY_UTC the day before yesterday is expected (today's run may not have finished).
- storage: the bucket is under retention.SIZE_LIMIT_BYTES.

Only facts about the lake go in; evaluate() is pure, so the rules are tested without R2.
"""

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

from flightops.ingestion.live_weather import silver_key as live_weather_key
from flightops.ingestion.opensky import DATASET as SNAPSHOTS
from flightops.live.anomalies import NOW_KEY as ANOMALIES_NOW_KEY
from flightops.live.grading import daily_key as graded_key
from flightops.live.grading import scores_key
from flightops.retention import SIZE_LIMIT_BYTES
from flightops.storage import LakeStorage, lake_key
from flightops.tracking.daily import tracked_flights_key

FIVE_MINUTE_MAX_AGE = timedelta(minutes=20)
DAILY_READY_UTC = time(21, 0)  # the daily job starts ~20:00 and takes ~10 minutes


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class Facts:
    """What the lake looks like now. Times are None when nothing was found."""

    now: datetime
    newest_snapshot: datetime | None
    newest_prediction: datetime | None
    anomalies_written: datetime | None
    live_weather_written: datetime | None
    daily_files: dict[str, bool]  # output name -> the expected day's file exists
    expected_day: date
    lake_bytes: int


def expected_daily_day(now: datetime) -> date:
    """The newest day the daily job should have finished by `now`."""
    back = 1 if now.time() >= DAILY_READY_UTC else 2
    return now.date() - timedelta(days=back)


def evaluate(facts: Facts) -> list[Check]:
    checks = []
    for name, written in (
        ("OpenSky snapshots", facts.newest_snapshot),
        ("in-flight predictions", facts.newest_prediction),
        ("unusual-flight flags", facts.anomalies_written),
        ("live airport weather", facts.live_weather_written),
    ):
        if written is None:
            checks.append(Check(name, False, "nothing written today or yesterday"))
            continue
        age = facts.now - written
        checks.append(
            Check(
                name,
                age <= FIVE_MINUTE_MAX_AGE,
                f"last written {age.total_seconds() / 60:.0f} min ago"
                f" (limit {FIVE_MINUTE_MAX_AGE.total_seconds() / 60:.0f})",
            )
        )
    for name, exists in facts.daily_files.items():
        checks.append(
            Check(
                name,
                exists,
                f"{facts.expected_day} {'written' if exists else 'missing'}"
                " (daily job, ~20:00 UTC)",
            )
        )
    checks.append(
        Check(
            "storage",
            facts.lake_bytes <= SIZE_LIMIT_BYTES,
            f"{facts.lake_bytes / 1e9:.2f} GB (alarm above {SIZE_LIMIT_BYTES / 1e9:.0f} GB;"
            " R2's free tier ends at 10 GB)",
        )
    )
    return checks


def _newest_stamp(lake: LakeStorage, dataset: str, now: datetime) -> datetime | None:
    """Newest <unix time>.parquet under silver or bronze `dataset`, today or yesterday."""
    stamps = []
    for day in (now.date(), now.date() - timedelta(days=1)):
        layer = "bronze" if dataset == SNAPSHOTS else "silver"
        prefix = f"{layer}/{dataset}/date={day.isoformat()}/"
        for key in lake.list_keys(prefix):
            name = key.rsplit("/", 1)[-1].removesuffix(".parquet")
            if name.isdigit():
                stamps.append(int(name))
        if stamps:
            break  # today's files are newer than any of yesterday's
    return datetime.fromtimestamp(max(stamps), UTC) if stamps else None


def _newest_written(lake: LakeStorage, keys: list[str]) -> datetime | None:
    times = [t for t in (lake.last_modified(k) for k in keys) if t is not None]
    return max(times) if times else None


def gather(lake: LakeStorage, now: datetime) -> Facts:
    expected = expected_daily_day(now)
    daily = {
        "tracked flights": tracked_flights_key(expected),
        "graded predictions": graded_key(expected),
        "live accuracy scores": scores_key(expected),
        "unusual-path flags": lake_key("silver", "track_anomalies", date=expected.isoformat()),
        # monitoring/drift.py drift_key (not imported: it pulls in the model code)
        "input drift": lake_key("gold", "inflight_drift", date=expected.isoformat()),
    }
    return Facts(
        now=now,
        newest_snapshot=_newest_stamp(lake, SNAPSHOTS, now),
        newest_prediction=_newest_stamp(lake, "inflight_predictions", now),
        anomalies_written=lake.last_modified(ANOMALIES_NOW_KEY),
        live_weather_written=_newest_written(
            lake, [live_weather_key(now.date()), live_weather_key(now.date() - timedelta(days=1))]
        ),
        daily_files={name: lake.exists(key) for name, key in daily.items()},
        expected_day=expected,
        lake_bytes=lake.total_bytes(),
    )
