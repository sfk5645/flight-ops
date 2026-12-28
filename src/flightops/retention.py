"""Rolling retention: keep only the most recent data in each dataset, so the lake stays a
fixed size (the R2 free tier is 10 GB, and nothing should grow forever).

Two kinds of rule:
- MONTHLY_RULES: keep the newest N months present (year=YYYY/month=MM partitions). Counted
  from the newest month in the dataset, not today, because BTS publishes ~2 months late.
- DAILY_RULES: keep the last N days before today (date=YYYY-MM-DD partitions).

Raw OpenSky snapshots (bronze/opensky_states/) are expired by an R2 lifecycle rule instead
(3 days, see docs/setup.md). Lifecycle rules count from upload time, which suits data written
once a day, but not BTS, whose months were all uploaded at once.

Only keys that sit inside a recognized partition folder can be deleted; anything else under a
prefix is left alone.

Safety net: after pruning, check_size fails if the bucket is over SIZE_LIMIT_BYTES. The rules
above should keep it near 4.5 GB (Nov 2026 projection); passing 8 GB means something stopped
being pruned or a dataset grew unexpectedly, and the failed run makes GitHub email the owner
well before the 10 GB free tier runs out.
"""

from __future__ import annotations

import logging
import re
from datetime import date, timedelta

from flightops.storage import LakeStorage

log = logging.getLogger(__name__)

BTS_MONTHS = 24
# Weather runs ahead of BTS (the in-flight model trains on recent weeks, BTS is ~2-3 months
# late), and the pre-departure training set needs weather back to the oldest BTS month: with
# only 24 weather months, loading recent ones would delete the oldest BTS months' weather.
WEATHER_MONTHS = BTS_MONTHS + 4

# R2's free tier is 10 GB (decimal); alert with room to spare.
SIZE_LIMIT_BYTES = 8 * 10**9

MONTHLY_RULES: dict[str, int] = {
    "bronze/bts_ontime/": BTS_MONTHS,
    "silver/bts_flights/": BTS_MONTHS,
    "quarantine/bts_flights/": BTS_MONTHS,
    "gold/fct_rotations/": BTS_MONTHS,
    # dbt rewrites the partitions it builds but leaves ones that dropped out of its inputs
    "gold/training_set/": BTS_MONTHS,
    "bronze/iem_metar/": WEATHER_MONTHS,
    "silver/airport_weather/": WEATHER_MONTHS,
    "quarantine/airport_weather/": WEATHER_MONTHS,
}

# Datasets written daily by the live pipeline, added as they are built (Phase 3+).
DAILY_RULES: dict[str, int] = {
    "silver/tracked_flights/": 90,
    "silver/track_points/": 90,
    "silver/adsblol_tracked_flights/": 90,
    "silver/adsblol_track_points/": 90,
    "gold/inflight_training_set/": 90,
    # live in-flight scoring (flows/predict_live.py): hourly bundles of snapshots cover the
    # longest window a run reads (~2.5 days); the cached destination history is rebuilt daily;
    # per-run predictions until grading (flows/grade_inflight.py) compacts them, with a day
    # of slack to re-run a failed daily job; graded days for shadow mode; daily scores
    "bronze/opensky_hourly/": 4,
    "silver/dest_history/": 3,
    "silver/inflight_predictions/": 4,
    # graded days (~17 MB each): shadow_check looks back 14 days at most; the daily scores
    # (gold/inflight_live_scores) keep the long view. 30 days made ~1 GB (Dec 27)
    "silver/inflight_predictions_daily/": 14,
    "silver/inflight_shadow/": 4,
    # hourly samples of live in-flight inputs (~2 MB a day) and the daily drift scores
    "silver/inflight_inputs/": 14,
    "gold/inflight_drift/": 90,
    # pre-departure lookups (features/predep.py): caches rebuilt per tracked day
    "silver/recent_legs/": 3,
    "silver/traffic_normal/": 3,
    # unusual-flight flags (live/anomalies.py): events kept for review; coverage map cache
    "silver/anomaly_events/": 90,
    "silver/track_anomalies/": 90,
    "silver/coverage_cells/": 3,
    # live airport weather (aviationweather.gov, flows/live_weather.py): ~1 MB a day
    "bronze/awc_metar/": 90,
    "silver/airport_weather_live/": 90,
    "silver/inflight_shadow_daily/": 14,
    "gold/inflight_live_scores/": 90,
}

_MONTH = re.compile(r"/year=(\d{4})/month=(\d{1,2})/[^/]+$")
_DAY = re.compile(r"/date=(\d{4}-\d{2}-\d{2})/[^/]+$")


def expired_month_keys(keys: list[str], keep: int) -> list[str]:
    """Keys whose (year, month) is older than the newest `keep` months present."""
    months = {key: (int(m[1]), int(m[2])) for key in keys if (m := _MONTH.search(key))}
    newest_first = sorted(set(months.values()), reverse=True)
    if len(newest_first) <= keep:
        return []
    cutoff = newest_first[keep - 1]  # the oldest month we keep
    return sorted(key for key, month in months.items() if month < cutoff)


def expired_day_keys(keys: list[str], keep: int, today: date) -> list[str]:
    """Keys whose date is before the last `keep` days (today counts as one of them)."""
    first_kept = (today - timedelta(days=keep - 1)).isoformat()
    return sorted(key for key in keys if (m := _DAY.search(key)) and m[1] < first_kept)


def prune(lake: LakeStorage, today: date, *, dry_run: bool = False) -> list[str]:
    """Apply every retention rule. Returns the deleted (or, with dry_run, deletable) keys."""
    deleted: list[str] = []
    for prefix, keep in MONTHLY_RULES.items():
        deleted += _delete(lake, prefix, expired_month_keys(lake.list_keys(prefix), keep), dry_run)
    for prefix, keep in DAILY_RULES.items():
        expired = expired_day_keys(lake.list_keys(prefix), keep, today)
        deleted += _delete(lake, prefix, expired, dry_run)
    return deleted


def _delete(lake: LakeStorage, prefix: str, keys: list[str], dry_run: bool) -> list[str]:
    if keys:
        action = "would delete" if dry_run else "deleting"
        log.info("%s %d expired files under %s (oldest %s)", action, len(keys), prefix, keys[0])
        if not dry_run:
            lake.delete(keys)
    return keys


def check_size(lake: LakeStorage, limit: int = SIZE_LIMIT_BYTES) -> int:
    """The bucket's total size in bytes; raises if it is over `limit`."""
    size = lake.total_bytes()
    log.info("lake size %.2f GB (limit %.0f GB)", size / 1e9, limit / 1e9)
    if size > limit:
        raise RuntimeError(
            f"the lake is {size / 1e9:.2f} GB, over the {limit / 1e9:.0f} GB safety limit "
            "(R2's free tier ends at 10 GB): find what grew before it reaches 10"
        )
    return size
