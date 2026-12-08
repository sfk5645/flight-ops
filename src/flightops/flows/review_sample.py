"""Pick a batch of unusual-flight events for the owner to review (live/review.py).

    uv run --env-file .env python -m flightops.flows.review_sample --since 2026-12-06T22:00

Writes review/batch.json (local, gitignored: it holds aircraft identifiers). Then start the
local API and open http://localhost:8000/review to mark each event real or not.

--since: only events first seen from then on (e.g. after a rule change), for the 5-minute
rules; the daily job's kinds (unusual_track, off_prediction) are taken from the last 3 days,
since their day's file only exists the evening after.
"""

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from flightops.flows.bts_history import AIRPORTS_KEY
from flightops.live import feedback, review
from flightops.storage import LakeStorage

BATCH = Path("review/batch.json")
DAILY_KINDS = {"unusual_track", "off_prediction"}
DAILY_LOOKBACK = timedelta(days=3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--since", type=datetime.fromisoformat, required=True, help="UTC")
    parser.add_argument("--per-kind", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    since = args.since.replace(tzinfo=args.since.tzinfo or UTC)
    now = datetime.now(UTC)

    lake = LakeStorage.from_settings()
    events = feedback.recent_events(lake, days=5)
    verdicts = feedback.labels(lake)
    reviewed = set(verdicts["event_id"]) if len(verdicts) else set()
    live = review.sample(events[~events["kind"].isin(DAILY_KINDS)], reviewed, since, args.per_kind)
    daily = review.sample(
        events[events["kind"].isin(DAILY_KINDS)], reviewed, now - DAILY_LOOKBACK, args.per_kind
    )
    batch = pd.concat([live, daily], ignore_index=True)
    tracks = review.paths(lake, batch, now)

    airports = lake.read_parquet(AIRPORTS_KEY, columns=["iata", "latitude", "longitude"])
    coords = {
        a: [round(lat, 4), round(lon, 4)]
        for a, lat, lon in zip(
            *(airports.column(c).to_pylist() for c in airports.schema.names), strict=True
        )
        if a
    }
    rows = []
    for event in batch.to_dict("records"):
        row = {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in event.items()}
        row = {k: (None if isinstance(v, float) and v != v else v) for k, v in row.items()}
        row["path"] = tracks.get(event["event_id"], [])
        row["airport_at"] = coords.get(event["airport"]) if event["airport"] else None
        rows.append(row)
    BATCH.parent.mkdir(exist_ok=True)
    BATCH.write_text(json.dumps({"made_at": now.isoformat(), "events": rows}))
    counts = batch["kind"].value_counts().to_dict()
    with_path = sum(1 for r in rows if r["path"])
    print(f"{len(rows)} events ({counts}), {with_path} with a path -> {BATCH}")


if __name__ == "__main__":
    main()
