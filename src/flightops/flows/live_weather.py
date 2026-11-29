"""Store the latest airport weather reports from aviationweather.gov (ingestion/live_weather.py).

    uv run --env-file .env python -m flightops.flows.live_weather

Runs every 5 minutes in the opensky-snapshot workflow. Safe to re-run: only reports not stored
yet are added.
"""

import logging

import pyarrow.compute as pc

from flightops.features.inflight import ROUTE_AIR_KEY
from flightops.ingestion.live_weather import (
    as_bronze,
    fetch_cache,
    our_stations,
    parse_cache,
    store,
)
from flightops.storage import LakeStorage
from flightops.tracking.daily import AIRPORTS_KEY

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    lake = LakeStorage.from_settings()
    airports = lake.read_parquet(AIRPORTS_KEY)
    # the airports BTS reports flights for: every origin and destination in the route table
    routes = lake.read_parquet(ROUTE_AIR_KEY, columns=["origin", "dest"])
    codes = set(pc.unique(routes.column("origin")).to_pylist()) | set(
        pc.unique(routes.column("dest")).to_pylist()
    )
    stations = our_stations(airports, codes)
    rows = parse_cache(fetch_cache())
    bronze = as_bronze(rows, stations)
    added = store(lake, bronze, airports)
    log.info(
        "%d current reports for %d of our %d airports; new: %s",
        bronze.num_rows,
        len(set(bronze.column("station").to_pylist())),
        len(stations),
        {d.isoformat(): n for d, n in added.items()} or "none",
    )


if __name__ == "__main__":
    main()
