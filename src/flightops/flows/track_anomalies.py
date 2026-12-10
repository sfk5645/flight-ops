"""Daily unusual-flight flags for one finished day (Phase 6, alongside the 5-minute rules).

    uv run --env-file .env python -m flightops.flows.track_anomalies               # yesterday
    uv run --env-file .env python -m flightops.flows.track_anomalies --date 2026-11-28

Runs in the daily workflow after that day's tracked flights are built and graded:
1. unusual_track: the Isolation Forest (models/anomaly/isolation_forest.py) scores every
   finished airline flight's path shape. The model is retrained first when it's missing or
   older than RETRAIN_AFTER_DAYS, on the TRAIN_DAYS days before.
2. off_prediction: flights that landed far outside the in-flight model's range given about an
   hour before landing (the prediction nearest 60 minutes out, between 45 and 75): more than
   OFF_MARGIN_MIN before P10 or after P90. Something happened that the model couldn't see
   (holding, a go-around). Only flights that landed where the model expected: when the
   destination guess was wrong the model timed a landing somewhere else, which says nothing
   about the flight (Dec 3-5: 185 of 254 such flags). Dec 10 review, 4 of 5 false: three
   were local flights (landing where they took off: training and sightseeing, any landing
   time is normal for them) and one prediction came from two garbled reports in a row in the
   South Atlantic. So: no local flights, and the position predicted from must be roughly on
   the way (origin -> position -> destination at most OFF_MAX_DETOUR times the direct route
   plus OFF_DETOUR_SLACK_KM).

Writes silver/track_anomalies/date=D/data.parquet (kept 90 days) in the same shape as the
5-minute events (live/anomalies.py), so feedback and the precision report treat them alike.
Safe to re-run.
"""

import argparse
import hashlib
import logging
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pyarrow as pa

from flightops.live.anomalies import EVENT_SCHEMA
from flightops.live.grading import daily_key as graded_key
from flightops.models.anomaly import isolation_forest as forest
from flightops.models.anomaly.track_features import track_features
from flightops.storage import LakeStorage, lake_key
from flightops.tracking.daily import AIRPORTS_KEY, track_points_key, tracked_flights_key

log = logging.getLogger(__name__)

OFF_MARGIN_MIN = 30
OFF_WINDOW = (45, 75)  # minutes before landing
OFF_MAX_DETOUR = 2.0
OFF_DETOUR_SLACK_KM = 300


def output_key(day: date) -> str:
    return lake_key("silver", "track_anomalies", date=day.isoformat())


def day_features(lake: LakeStorage, day: date, airports: pa.Table) -> pd.DataFrame | None:
    flights, points = tracked_flights_key(day), track_points_key(day)
    if not (lake.exists(flights) and lake.exists(points)):
        return None
    table = track_features(lake.read_parquet(flights), lake.read_parquet(points), airports)
    rows: pd.DataFrame = table.to_pandas()
    return rows


def model_for(lake: LakeStorage, day: date, airports: pa.Table) -> forest.TrackModel:
    model = forest.load_current(lake)
    if model and (day - model.trained_on).days < forest.RETRAIN_AFTER_DAYS:
        return model
    days = [day - timedelta(days=n) for n in range(1, forest.TRAIN_DAYS + 1)]
    frames = [f for f in (day_features(lake, d, airports) for d in days) if f is not None]
    if not frames:
        raise FileNotFoundError(f"no tracked days before {day} to train on")
    model = forest.train(pd.concat(frames, ignore_index=True), day)
    key = forest.save(lake, model)
    log.info("trained the track model on %d flights from %d days: %s", model.flights,
             len(frames), key)  # fmt: skip
    return model


def _event(kind: str, subject: str, day: date, **values: object) -> dict[str, object]:
    first = values.pop("first_seen")
    return {
        "event_id": hashlib.sha1(f"{kind}|{subject}|{day}".encode()).hexdigest()[:16],
        "kind": kind, "subject": subject, "first_seen": first, "last_seen": first, "runs": 1,
        **values,
    }  # fmt: skip


def unusual_tracks(
    model: forest.TrackModel, rows: pd.DataFrame, day: date
) -> list[dict[str, object]]:
    scored = model.flag(rows)
    flagged = scored[scored["flagged"]].sort_values("score")
    reasons = forest.explain(flagged, scored)
    return [
        _event(
            "unusual_track", f"{r.icao24}@{r.first_air_time:%Y%m%d%H%M}", day,
            icao24=r.icao24, callsign=r.callsign, airport=r.dest, latitude=None,
            longitude=None, altitude_m=None, first_seen=r.first_air_time,
            detail=f"{r.origin}-{r.dest}: {why}", severity="medium",
        )
        for r, why in zip(flagged.itertuples(), reasons, strict=True)
    ]  # fmt: skip


def _km(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    a = (np.sin(np.radians(lat2 - lat1) / 2) ** 2 + np.cos(np.radians(lat1))
         * np.cos(np.radians(lat2)) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)  # fmt: skip
    return pd.Series(6371 * 2 * np.arcsin(np.sqrt(a)), index=lat1.index)


def on_the_way(graded: pd.DataFrame, airports: pd.DataFrame) -> pd.Series:
    """True where origin -> position -> destination is plausible for this route (a garbled
    position is far off it). Rows without a stored position (files before Dec 10 2026) pass."""
    if "latitude" not in graded:
        return pd.Series(True, index=graded.index)
    where = (airports.dropna(subset=["iata"]).drop_duplicates("iata")
             .set_index("iata")[["latitude", "longitude"]])  # fmt: skip
    o = where.reindex(graded["origin"]).set_axis(graded.index)
    d = where.reindex(graded["actual_dest"]).set_axis(graded.index)
    lat, lon = graded["latitude"], graded["longitude"]
    route = _km(o.latitude, o.longitude, d.latitude, d.longitude)
    via = _km(o.latitude, o.longitude, lat, lon) + _km(lat, lon, d.latitude, d.longitude)
    ok = via <= OFF_MAX_DETOUR * route + OFF_DETOUR_SLACK_KM
    return ok | via.isna()


def off_prediction(lake: LakeStorage, day: date, airports: pd.DataFrame) -> list[dict[str, object]]:
    if not lake.exists(graded_key(day)):
        return []
    graded = lake.read_parquet(graded_key(day)).to_pandas()
    graded = graded[
        (graded["outcome"] == "graded")
        & graded["minutes_to_landing"].between(*OFF_WINDOW)
        & (graded["dest"] == graded["actual_dest"])
        & (graded["origin"] != graded["actual_dest"])  # local flights
    ]  # fmt: skip
    if graded.empty:
        return []
    graded = graded[on_the_way(graded, airports)]
    if graded.empty:
        return []
    graded["from_hour"] = (graded["minutes_to_landing"] - 60).abs()
    nearest = graded.sort_values("from_hour").groupby(["icao24", "first_air_time"]).head(1)
    late = nearest["minutes_to_landing"] - nearest["minutes_p90"]
    early = nearest["minutes_p10"] - nearest["minutes_to_landing"]
    off = nearest[(late > OFF_MARGIN_MIN) | (early > OFF_MARGIN_MIN)]
    events = []
    for r in off.itertuples():
        gap = r.minutes_to_landing - r.minutes_p90
        text = (f"landed {gap:.0f} min after the latest expected (P90)" if gap > 0 else
                f"landed {r.minutes_p10 - r.minutes_to_landing:.0f} min before the earliest"
                " expected (P10)")  # fmt: skip
        events.append(
            _event(
                "off_prediction", f"{r.icao24}@{r.first_air_time:%Y%m%d%H%M}", day,
                icao24=r.icao24, callsign=None, airport=r.actual_dest, latitude=None,
                longitude=None, altitude_m=None, first_seen=r.position_time,
                detail=f"{r.origin}-{r.actual_dest}: {text}, predicted about an hour out",
                severity="medium",
            )
        )  # fmt: skip
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, help="UTC day (default: yesterday)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    day = args.date or datetime.now(UTC).date() - timedelta(days=1)

    lake = LakeStorage.from_settings()
    airports = lake.read_parquet(AIRPORTS_KEY)
    rows = day_features(lake, day, airports)
    events = []
    if rows is not None:
        events += unusual_tracks(model_for(lake, day, airports), rows, day)
    events += off_prediction(lake, day, airports.to_pandas())
    frame = pd.DataFrame(events, columns=EVENT_SCHEMA.names)
    table = pa.Table.from_pandas(frame, schema=EVENT_SCHEMA, preserve_index=False)
    lake.write_parquet(output_key(day), table, overwrite=True)
    counts = frame["kind"].value_counts().to_dict()
    print(f"{day}: {len(frame)} daily flags {counts}; flights scored: "
          f"{0 if rows is None else len(rows)}")  # fmt: skip


if __name__ == "__main__":
    main()
