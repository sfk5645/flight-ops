"""Predict when every tracked plane in the air will land, with the champion in-flight model.

    uv run --env-file .env python -m flightops.flows.predict_live

Runs right after each 5-minute OpenSky snapshot (same workflow). One run:
1. finds the newest snapshot and the newest day in silver/tracked_flights;
2. reads the snapshots since 12 hours before the first day not yet tracked (live/window.py);
3. builds the model's inputs for each plane still flying (features/inflight.py, checked against
   training by flows/check_inflight_parity.py);
4. loads the `champion` version from the registry (live/champion.py) and predicts minutes to
   landing (P10, P50, P90);
5. writes silver/inflight_predictions/date=D/<snapshot time>.parquet (and once an hour the
   inputs, silver/inflight_inputs, for the drift check);
6. in shadow mode (a `challenger` alias on a version other than the champion), scores the
   same planes with the challenger into silver/inflight_shadow (graded daily, never shown);
7. flags unusual flights (live/anomalies.py: emergencies, holding, diversions, lost signal,
   airport slowdowns).

Re-running for the same snapshot rewrites the same file. Planes whose usual destination isn't
known (or isn't a BTS airport) get no prediction, as in training.
"""

import argparse
import logging
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
import pyarrow as pa

from flightops.features.inflight import (
    Reference,
    cached_history,
    latest_tracked_day,
    live_features,
    live_weather_reports,
    window_start,
    with_dest_weather,
)
from flightops.features.predep import LEG_COLUMNS, LIVE_LEGS_KEY
from flightops.live import anomalies
from flightops.live.champion import challenger_version, load_champion, load_version
from flightops.live.window import latest_snapshot, window_positions
from flightops.models.delay.inflight import CATEGORICAL, FEATURES
from flightops.models.registry import INFLIGHT, input_names, signature_example
from flightops.storage import LakeStorage, lake_key
from flightops.tracking.daily import track_flights

log = logging.getLogger(__name__)

DATASET = "inflight_predictions"
# The challenger's predictions in shadow mode: same format, never shown, graded alongside.
SHADOW = "inflight_shadow"
# Once an hour (a different 5-minute slot each hour), the live inputs themselves (drift check).
INPUTS = "inflight_inputs"
INPUTS_EVERY_MINUTES = 5
# Raw snapshots last 3 days; if the daily job stops, the window can't reach back further.
MAX_WINDOW = timedelta(hours=66)

IDENTITY = ["icao24", "first_air_time", "position_time", "callsign", "carrier", "flight_number",
            "origin", "dest", "latitude", "longitude", "altitude_m", "speed_ms"]  # fmt: skip


def predictions_key(snapshot: datetime, dataset: str = DATASET) -> str:
    return lake_key(
        "silver", dataset, f"{int(snapshot.timestamp())}.parquet", date=snapshot.date().isoformat()
    )


def prediction_table(
    model: Any, features: pd.DataFrame, snapshot: datetime, version: str
) -> pa.Table:
    """One row per plane: who and where it is, minutes to landing and landing times."""
    # inputs exactly as the logged signature expects them (its own columns, text categories,
    # float numbers): in shadow mode the two versions may use different inputs
    inputs = signature_example(features[input_names(model)], CATEGORICAL)
    minutes = (
        model.predict(inputs) if len(features) else pd.DataFrame(columns=["p10", "p50", "p90"])
    )
    out = features[IDENTITY].copy()
    out.insert(0, "predicted_at", snapshot)
    for q in ("p10", "p50", "p90"):
        out[f"minutes_{q}"] = minutes[q].to_numpy(dtype="float32")
        out[f"landing_{q}"] = out["position_time"] + pd.to_timedelta(minutes[q].to_numpy(), "min")
    out["model_version"] = version
    return pa.Table.from_pandas(out, preserve_index=False)


def predict(lake: LakeStorage, now: datetime) -> pa.Table:
    started = time.monotonic()
    snapshot = latest_snapshot(lake, now)
    latest_day = latest_tracked_day(lake)
    start = window_start(latest_day)
    if snapshot - start > MAX_WINDOW:
        log.warning(
            "silver/tracked_flights ends %s (is the daily job running?); window cut to %s",
            latest_day,
            MAX_WINDOW,
        )
        start = snapshot - MAX_WINDOW

    positions = window_positions(lake, start, snapshot)
    reference = Reference.load(lake)
    history = cached_history(lake, latest_day)
    loaded = time.monotonic()
    flights = track_flights(positions, reference.airports, reference.airlines)
    # every leg seen so far, for pre-departure lookups (features/predep.py): saves them redoing
    # the tracking, which needs this same ~2-day window
    lake.write_parquet(LIVE_LEGS_KEY, flights.select(LEG_COLUMNS), overwrite=True)
    features = live_features(positions, history, reference, latest_day, flights).to_pandas()
    features = with_dest_weather(features, live_weather_reports(lake, snapshot))
    built = time.monotonic()
    if snapshot.minute // INPUTS_EVERY_MINUTES == snapshot.hour % (60 // INPUTS_EVERY_MINUTES):
        # once an hour, the model's inputs as they were live, for the drift check
        # (monitoring/drift.py): inputs only, no aircraft identifiers. The minute moves on 5
        # each hour (00:00, 01:05, ... 11:55, 12:00, ...): always the same minute would make
        # inputs tied to the clock, like the weather report's age, look different from training
        lake.write_parquet(
            predictions_key(snapshot, INPUTS), pa.Table.from_pandas(
                features[FEATURES], preserve_index=False
            ), overwrite=True,
        )  # fmt: skip

    model, version = load_champion(lake, INFLIGHT)
    table = prediction_table(model, features, snapshot, version)
    lake.write_parquet(predictions_key(snapshot), table, overwrite=True)

    shadow = challenger_version(INFLIGHT)
    if shadow:
        challenger = load_version(lake, INFLIGHT, shadow)
        shadow_table = prediction_table(challenger, features, snapshot, shadow)
        lake.write_parquet(predictions_key(snapshot, SHADOW), shadow_table, overwrite=True)
        log.info("shadow mode: challenger v%s scored the same %d planes", shadow, len(features))

    # unusual-flight flags (Phase 6); a failure there must not cost the predictions above
    try:
        anomalies.run(lake, snapshot, positions, flights, reference.airports)
    except Exception:
        log.exception("anomaly rules failed")

    log.info(
        "%s: %d planes predicted with %s v%s from %d snapshot rows (%s to %s); read %.0f s,"
        " inputs %.0f s, total %.0f s",
        snapshot.strftime("%Y-%m-%d %H:%M"),
        table.num_rows,
        INFLIGHT,
        version,
        positions.num_rows,
        start.strftime("%m-%d %H:%M"),
        snapshot.strftime("%m-%d %H:%M"),
        loaded - started,
        built - loaded,
        time.monotonic() - started,
    )
    return table


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("mlflow").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--now", help="UTC time to predict as of (default: now)")
    args = parser.parse_args()
    now = datetime.fromisoformat(args.now).replace(tzinfo=UTC) if args.now else datetime.now(UTC)
    predict(LakeStorage.from_settings(), now)


if __name__ == "__main__":
    main()
