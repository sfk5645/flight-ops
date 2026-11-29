"""Live airport weather: current reports (METARs) from aviationweather.gov.

The training data's weather comes from the Iowa Environmental Mesonet archive
(ingestion/weather.py); live predictions need the same reports as they are issued.
aviationweather.gov (NOAA) publishes the latest report of every station worldwide as one
file, refreshed every minute and meant for bulk use (its API asks big users to read the cache
files rather than query station by station; limit 100 requests a minute, custom User-Agent).

Every 5 minutes (after the OpenSky snapshot) the job downloads it (~260 KB), keeps our airports,
and adds reports it hasn't seen to that day's bronze file
(bronze/awc_metar/date=D/data.parquet, D = the report's UTC day). Rows are only ever added, never
changed. Silver (silver/airport_weather_live/date=D) is then rebuilt from the day's bronze with
silver.weather.build_silver, the exact function the IEM history goes through, so a
thunderstorm or IFR live means what it meant in training.

To get there, rows are put in IEM's shape (as text, like IEM's download):
- station: IEM's id (KORD -> ORD, see weather.iem_station)
- valid: 'YYYY-MM-DD HH:MM' in UTC
- vsby: '10+' (more than 10 miles) -> '10' (IEM writes 10.00)
- three cloud layers: the file has four; IEM keeps three. A sky hidden by fog or snow is
  'OVX' here with its height in vert_vis_ft, 'VV' + height in IEM. A clear sky has no layer
  here but CLR/SKC in IEM (read from the report text), or its flight category would be lost.
- wxcodes, sknt, gust: present weather, wind and gust (same METAR codes and knots)
"""

import csv
import gzip
import io
import logging
import re
from datetime import date

import httpx
import pyarrow as pa
import pyarrow.compute as pc

from flightops.ingestion.download import USER_AGENT
from flightops.ingestion.weather import FIELDS, iem_station
from flightops.silver.weather import build_silver
from flightops.storage import LakeStorage, lake_key

log = logging.getLogger(__name__)

CACHE_URL = "https://aviationweather.gov/data/cache/metars.cache.csv.gz"
BRONZE = "awc_metar"
SILVER = "airport_weather_live"
COLUMNS = ["station", "valid", *FIELDS, "raw_text"]
_CLEAR = re.compile(r" (CLR|SKC)(?= |$)")


def bronze_key(day: date) -> str:
    return lake_key("bronze", BRONZE, date=day.isoformat())


def silver_key(day: date) -> str:
    return lake_key("silver", SILVER, date=day.isoformat())


def fetch_cache() -> bytes:
    response = httpx.get(CACHE_URL, headers={"User-Agent": USER_AGENT}, timeout=60)
    response.raise_for_status()
    return response.content


def parse_cache(content: bytes) -> list[dict[str, str]]:
    """The cache file's rows in IEM's shape (all text). Rows with a station id repeated in the
    header (four sky_cover / cloud_base_ft_agl pairs) are read by position."""
    reader = csv.reader(io.StringIO(gzip.decompress(content).decode()))
    header = next(reader)
    at = {name: header.index(name) for name in header}
    covers = [i for i, name in enumerate(header) if name == "sky_cover"]
    bases = [i for i, name in enumerate(header) if name == "cloud_base_ft_agl"]
    rows = []
    for values in reader:
        if len(values) != len(header):
            continue
        observed = values[at["observation_time"]]  # 2026-11-29T22:27:00.000Z
        layers = []
        for c, b in list(zip(covers, bases, strict=True))[:3]:
            cover, base = values[c], values[b]
            if cover == "OVX":  # sky obscured: IEM's VV with the vertical visibility
                cover, base = "VV", values[at["vert_vis_ft"]]
            layers.append((cover, base))
        if not layers[0][0]:
            # a clear sky has no layer in this file; IEM writes CLR (or SKC) as the first one
            clear = _CLEAR.search(values[at["raw_text"]].split(" RMK")[0])
            if clear:
                layers[0] = (clear.group(1), "")
        rows.append(
            {
                "station": values[at["station_id"]],
                "valid": observed[:10] + " " + observed[11:16] if len(observed) >= 16 else "",
                "vsby": values[at["visibility_statute_mi"]].rstrip("+"),
                **{f"skyc{n}": cover for n, (cover, _) in enumerate(layers, 1)},
                **{f"skyl{n}": base for n, (_, base) in enumerate(layers, 1)},
                "wxcodes": values[at["wx_string"]],
                "sknt": values[at["wind_speed_kt"]],
                "gust": values[at["wind_gust_kt"]],
                "raw_text": values[at["raw_text"]],
            }
        )
    return rows


def our_stations(airports: pa.Table, iata_codes: set[str]) -> dict[str, str]:
    """aviationweather.gov station id (ICAO) -> IEM id, for the airports we predict for."""
    stations = {}
    for iata, icao in zip(
        airports.column("iata").to_pylist(), airports.column("icao").to_pylist(), strict=True
    ):
        if iata in iata_codes and icao:
            stations[icao] = iem_station(iata, icao)
    return stations


def as_bronze(rows: list[dict[str, str]], stations: dict[str, str]) -> pa.Table:
    kept = [r | {"station": stations[r["station"]]} for r in rows if r["station"] in stations]
    return pa.table({name: [r.get(name, "") for r in kept] for name in COLUMNS})


def store(lake: LakeStorage, new: pa.Table, airports: pa.Table) -> dict[date, int]:
    """Add reports not yet in their day's bronze file; rebuild that day's silver. Returns how
    many reports were added per day."""
    added: dict[date, int] = {}
    days = {date.fromisoformat(v[:10]) for v in new.column("valid").to_pylist() if v}
    for day in sorted(days):
        today = new.filter(pc.starts_with(new.column("valid"), day.isoformat()))
        key = bronze_key(day)
        if lake.exists(key):
            stored = lake.read_parquet(key)
            seen = set(
                zip(
                    stored.column("station").to_pylist(),
                    stored.column("valid").to_pylist(),
                    stored.column("raw_text").to_pylist(),
                    strict=True,
                )
            )
            keep = [
                (s, v, t) not in seen
                for s, v, t in zip(
                    today.column("station").to_pylist(),
                    today.column("valid").to_pylist(),
                    today.column("raw_text").to_pylist(),
                    strict=True,
                )
            ]
            today = today.filter(pa.array(keep))
            combined = pa.concat_tables([stored, today])
        else:
            combined = today
        if today.num_rows == 0:
            continue
        lake.write_parquet(key, combined, overwrite=True)
        silver = build_silver(combined, airports).valid
        lake.write_parquet(silver_key(day), silver, overwrite=True)
        added[day] = today.num_rows
    return added
