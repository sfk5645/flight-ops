"""Training/serving skew check for the in-flight model: replay past moments through the live
input code and compare with the training rows for the same plane at the same moment.

    uv run --env-file .env python -m flightops.flows.check_inflight_parity \\
        --truth /path/to/inflight_training_set --start 2026-11-28T20:30 --end 2026-11-29T04:00

`--truth` is a copy of gold/inflight_training_set built after the replayed days (dbt var
inflight_training_set_location). For each replay time T the live code gets only what a live
run at T would have: snapshots up to T (from R2, or a local copy with --positions, since raw
snapshots expire after 3 days) and the silver/tracked_flights days the daily job had written
by then. Live moments are each plane's newest position, training moments one every 15
minutes, so they're compared where they fall on the same position.

Reports how many training flights in the air at T the live code found, and for every input
how many compared moments differ. Prints counts only, never aircraft identifiers.
"""

import argparse
import logging
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from flightops.features.inflight import (
    Reference,
    live_features,
    live_weather_reports,
    load_history,
    window_start,
    with_dest_weather,
)
from flightops.ingestion.opensky import DATASET
from flightops.models.delay.inflight import CATEGORICAL, FEATURES
from flightops.storage import LakeStorage
from flightops.tracking.segments import GAP_S, POSITION_COLUMNS

log = logging.getLogger(__name__)

# The daily job for day D runs at ~20:00 UTC on D+1 (cron-job.org); allow it half an hour.
DAILY_READY = timedelta(hours=20, minutes=30)
KEY = ["icao24", "first_air_time", "position_time"]
COMPARED = FEATURES  # includes dest (the expected destination)


def latest_day_at(moment: datetime) -> date:
    """Newest silver/tracked_flights day a live run at `moment` would find."""
    today = moment.date()
    ready = moment - datetime.combine(today, datetime.min.time(), tzinfo=UTC) >= DAILY_READY
    return today - timedelta(days=1 if ready else 2)


def snapshot_positions(lake: LakeStorage, start: datetime, end: datetime) -> pa.Table:
    keys = []
    day = start.date()
    while day <= end.date():
        keys += lake.list_keys(f"bronze/{DATASET}/date={day.isoformat()}/")
        day += timedelta(days=1)
    keys = [
        k
        for k in keys
        if start.timestamp() <= int(k.rsplit("/", 1)[1].removesuffix(".parquet")) <= end.timestamp()
    ]
    return lake.read_parquet_many(sorted(keys), columns=POSITION_COLUMNS)


def compare(live: pd.DataFrame, truth: pd.DataFrame) -> tuple[dict[str, int], dict[str, float]]:
    """Moments in both; per input how many differ (nulls equal nulls) and the largest
    difference of a numeric input."""
    both = live.merge(truth, on=KEY, suffixes=("_live", "_train"))
    counts, largest = {"compared": len(both)}, {}
    for column in COMPARED:
        a, b = both[f"{column}_live"], both[f"{column}_train"]
        if column in CATEGORICAL:
            same = (a.astype(str) == b.astype(str)) | (a.isna() & b.isna())
        else:
            a = pd.to_numeric(a, errors="coerce").astype(float)
            b = pd.to_numeric(b, errors="coerce").astype(float)
            gap = (a - b).abs()
            same = gap.le(1e-6) | (a.isna() & b.isna())
            largest[column] = float(gap[~same].max()) if (~same).any() else 0.0
        counts[column] = int((~same).sum())
    return counts, largest


def visible_planes(positions: pa.Table, moment: datetime) -> set[str]:
    """Planes with an airborne position in the GAP_S before `moment` (the rest are out of
    sight: a coverage hole or not yet reappeared, so nothing to predict from)."""
    recent = positions.filter(
        pc.and_(
            pc.greater_equal(positions.column("time_position"), moment.timestamp() - GAP_S),
            pc.invert(pc.fill_null(positions.column("on_ground"), False)),
        )
    )
    return set(recent.column("icao24").to_pylist())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--truth", required=True, help="local inflight_training_set copy")
    parser.add_argument("--positions", help="local Parquet of raw snapshots (default: R2)")
    parser.add_argument("--start", required=True, help="first replay time, UTC")
    parser.add_argument("--end", required=True, help="last replay time, UTC")
    parser.add_argument("--every-min", type=int, default=25)
    args = parser.parse_args()

    lake = LakeStorage.from_settings()
    reference = Reference.load(lake)
    truth = pq.read_table(args.truth, filters=[("feed", "=", "opensky")]).to_pandas()
    truth = truth[[*KEY, *COMPARED]]
    flights = truth.groupby(["icao24", "first_air_time"]).position_time.agg(["min", "max"])
    local = pq.read_table(args.positions) if args.positions else None

    moment = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
    end = datetime.fromisoformat(args.end).replace(tzinfo=UTC)
    totals: dict[str, int] = {}
    largest: dict[str, float] = {}
    airborne = found = out_of_sight = 0
    while moment <= end:
        latest = latest_day_at(moment)
        first = window_start(latest)
        if local is not None:
            times = local.column("snapshot_time")
            keep = pc.and_(
                pc.greater_equal(times, int(first.timestamp())),
                pc.less_equal(times, int(moment.timestamp())),
            )
            positions = local.filter(keep)
        else:
            positions = snapshot_positions(lake, first, moment)
        features = live_features(positions, load_history(lake, latest), reference, latest)
        # destination weather as predict_live adds it (live feed reports, since Nov 29 2026)
        live = with_dest_weather(features.to_pandas(), live_weather_reports(lake, moment))

        # training flights in the air at T: a moment before and after it
        in_air = flights[(flights["min"] <= moment) & (flights["max"] >= moment)]
        seen = in_air.index.isin(live.set_index(["icao24", "first_air_time"]).index)
        visible = in_air.index.get_level_values("icao24").isin(visible_planes(positions, moment))
        airborne += len(in_air)
        found += int(seen.sum())
        out_of_sight += int((~seen & ~visible).sum())

        counts, gaps = compare(live, truth)
        for key, value in counts.items():
            totals[key] = totals.get(key, 0) + value
        for key, gap in gaps.items():
            largest[key] = max(largest.get(key, 0.0), gap)
        log.info(
            "%s (tracked days to %s): %d live moments, %d compared, differing: %s",
            moment.strftime("%Y-%m-%d %H:%M"),
            latest,
            len(live),
            counts["compared"],
            {k: v for k, v in counts.items() if k != "compared" and v} or "none",
        )
        moment += timedelta(minutes=args.every_min)

    print("\n## In-flight parity: live inputs vs training rows\n")
    missed = airborne - found - out_of_sight
    print(f"Training flights in the air at the replay times: {airborne}")
    print(f"- found live: {found} ({found / max(airborne, 1):.1%})")
    print(
        f"- out of sight at that time (no position in the last {GAP_S // 60} min):"
        f" {out_of_sight} ({out_of_sight / max(airborne, 1):.1%})"
    )
    print(f"- visible but not predicted: {missed} ({missed / max(airborne, 1):.1%})")
    compared = totals.get("compared", 0)
    print(f"\nMoments compared: {compared}\n")
    print("| input | moments that differ | share | largest difference |\n|---|---|---|---|")
    for column in COMPARED:
        n = totals.get(column, 0)
        shown = f"{largest[column]:.2f}" if column in largest else "-"
        print(f"| {column} | {n} | {n / max(compared, 1):.2%} | {shown} |")


if __name__ == "__main__":
    main()
