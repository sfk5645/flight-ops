"""Predict when every tracked plane in the air will land, with the champion in-flight model.

    uv run --env-file .env python -m flightops.flows.predict_live

Runs right after each 5-minute OpenSky snapshot (same workflow). One run:
1. finds the newest snapshot and the newest day in silver/tracked_flights;
2. reads the snapshots since 12 hours before the first day not yet tracked (live/window.py);
3. builds the model's inputs for each plane still flying (features/inflight.py, checked against
   training by flows/check_inflight_parity.py);
4. loads the `champion` version from the registry (live/champion.py) and predicts minutes to
   landing (P10, P50, P90);
5. writes silver/inflight_predictions/date=D/<snapshot time>.parquet.

Re-running for the same snapshot rewrites the same file. Planes whose usual destination isn't
known (or isn't a BTS airport) get no prediction, as in training.
"""

import argparse
import logging
import time
from datetime import UTC, datetime, timedelta

import pandas as pd
import pyarrow as pa

from flightops.features.inflight import (
    Reference,
    cached_history,
    latest_tracked_day,
    live_features,
    window_start,
)
from flightops.live.champion import load_champion
from flightops.live.window import latest_snapshot, window_positions
from flightops.models.delay.inflight import CATEGORICAL, FEATURES
from flightops.models.registry import INFLIGHT, signature_example
from flightops.storage import LakeStorage, lake_key

log = logging.getLogger(__name__)

DATASET = "inflight_predictions"
# Raw snapshots last 3 days; if the daily job stops, the window can't reach back further.
MAX_WINDOW = timedelta(hours=66)

IDENTITY = ["icao24", "first_air_time", "position_time", "callsign", "carrier", "flight_number",
            "origin", "dest", "latitude", "longitude", "altitude_m", "speed_ms"]  # fmt: skip


def predictions_key(snapshot: datetime) -> str:
    return lake_key(
        "silver", DATASET, f"{int(snapshot.timestamp())}.parquet", date=snapshot.date().isoformat()
    )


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
    features = live_features(positions, history, reference, latest_day).to_pandas()
    built = time.monotonic()

    model, version = load_champion(lake, INFLIGHT)
    # inputs exactly as the logged signature expects them (text categories, float numbers)
    inputs = signature_example(features[FEATURES], CATEGORICAL)
    minutes = (
        model.predict(inputs) if len(features) else pd.DataFrame(columns=["p10", "p50", "p90"])
    )
    out = features[IDENTITY].copy()
    out.insert(0, "predicted_at", snapshot)
    for q in ("p10", "p50", "p90"):
        out[f"minutes_{q}"] = minutes[q].to_numpy(dtype="float32")
        out[f"landing_{q}"] = out["position_time"] + pd.to_timedelta(minutes[q].to_numpy(), "min")
    out["model_version"] = version
    table = pa.Table.from_pandas(out, preserve_index=False)
    lake.write_parquet(predictions_key(snapshot), table, overwrite=True)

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
