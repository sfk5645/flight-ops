"""Pre-departure lookup: how late will this flight arrive?

The user gives the flight (airline, number, airports) and its scheduled departure and arrival in
local time, from their booking. This module gathers the model's 51 inputs exactly as training
did (features/predep.py, checked against training rows by flows/check_predep_inputs.py) and asks
the `champion` pre-departure model for P10 / P50 / P90 minutes late at arrival.

Prediction moment: the model was trained for 1 hour before scheduled departure. Asked within
that hour (or later), inputs are taken as they were at that moment; asked earlier, as they are
now (the answer is then a little less sure: some of the day's information isn't in yet).

Slow-changing tables (airports, delay history, holidays, the model) are loaded once; the live
ones (tracked legs, normal traffic, weather) are reloaded when older than REFRESH.
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa

from flightops.features.inflight import latest_tracked_day
from flightops.features.predep import (
    HISTORY_KEY,
    HOLIDAYS_KEY,
    LIVE_LEGS_KEY,
    bts_carriers,
    cached_traffic_normal,
    combine_legs,
    flight_inputs,
    history_inputs,
    recent_legs,
    tracking_inputs,
    weather_inputs,
)
from flightops.ingestion.live_weather import silver_key as weather_key
from flightops.live.champion import champion_version, load_version
from flightops.models.delay.features import CATEGORICAL, FEATURES
from flightops.models.registry import PREDEP, signature_example
from flightops.storage import LakeStorage
from flightops.tracking.daily import AIRPORTS_KEY

log = logging.getLogger(__name__)

LEAD = timedelta(hours=1)
REFRESH = timedelta(minutes=5)


class BadQueryError(ValueError):
    """The request can't be answered (unknown airport, times that don't make sense)."""


@dataclass(frozen=True)
class FlightQuery:
    carrier: str  # IATA airline code as in BTS, e.g. DL
    flight_number: int
    origin: str
    dest: str
    departure_local: datetime  # scheduled, local time at the origin (no time zone)
    arrival_local: datetime  # scheduled, local time at the destination


@dataclass
class _Live:
    loaded_at: float
    legs: pa.Table
    normal: pa.Table
    weather: pa.Table


@dataclass
class PredepLookup:
    lake: LakeStorage
    airports: pa.Table = field(init=False)
    history: pa.Table = field(init=False)
    holidays: pa.Table = field(init=False)
    carriers: list[str] = field(init=False)
    model: Any = field(init=False)
    version: str = field(init=False)
    _live: _Live | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.airports = self.lake.read_parquet(AIRPORTS_KEY)
        self.history = self.lake.read_parquet(HISTORY_KEY)
        self.holidays = self.lake.read_parquet(HOLIDAYS_KEY)
        self.carriers = bts_carriers(self.history)
        self.version = champion_version(self.lake, PREDEP)
        self.model = load_version(self.lake, PREDEP, self.version)
        self._tz = dict(
            zip(
                self.airports.column("iata").to_pylist(),
                self.airports.column("tz").to_pylist(),
                strict=True,
            )
        )

    def _live_tables(self, now: datetime) -> _Live:
        if self._live and time.monotonic() - self._live.loaded_at < REFRESH.total_seconds():
            return self._live
        latest = latest_tracked_day(self.lake)
        legs = combine_legs(
            recent_legs(self.lake, latest), self.lake.read_parquet(LIVE_LEGS_KEY), latest
        )
        normal = cached_traffic_normal(self.lake, latest, self.airports, self.carriers)
        days = [now.date() - timedelta(days=1), now.date()]
        keys = [weather_key(d) for d in days if self.lake.exists(weather_key(d))]
        weather = self.lake.read_parquet_many(keys) if keys else pa.table({})
        self._live = _Live(time.monotonic(), legs, normal, weather)
        return self._live

    def _utc(self, airport: str, local: datetime) -> datetime:
        tz = self._tz.get(airport)
        if not tz:
            raise BadQueryError(f"unknown airport {airport}")
        return local.replace(tzinfo=ZoneInfo(tz)).astimezone(UTC)

    def predict(self, query: FlightQuery, now: datetime | None = None) -> dict[str, Any]:
        now = now or datetime.now(UTC)
        dep = self._utc(query.origin, query.departure_local)
        arr = self._utc(query.dest, query.arrival_local)
        if arr <= dep:
            raise BadQueryError("scheduled arrival must be after departure")
        if query.carrier not in self.carriers:
            raise BadQueryError(f"{query.carrier} isn't one of the airlines BTS reports")

        notes = []
        moment = min(dep - LEAD, now)
        if moment < dep - LEAD:
            notes.append(
                "More than an hour before departure: today's traffic, inbound plane and weather"
                " are as of now. The model is most accurate when asked within the last hour."
            )
        if now > dep:
            notes.append("Scheduled departure has passed; inputs are as of an hour before it.")

        local_date: date = dep.astimezone(ZoneInfo(self._tz[query.origin])).date()
        flight = pa.Table.from_pylist(
            [
                {
                    "carrier": query.carrier,
                    "flight_number": query.flight_number,
                    "origin": query.origin,
                    "dest": query.dest,
                    "sched_dep_utc": dep,
                    "sched_arr_utc": arr,
                    "prediction_time": moment,
                    "flight_date": local_date,
                    "month_index": local_date.year * 12 + local_date.month - 1,
                }
            ]
        )
        basics = flight_inputs(flight, self.history, self.holidays, self.airports)
        flight = flight.append_column(
            "sched_dep_hour_local", basics.column("sched_dep_hour_local")
        ).append_column("sched_arr_hour_local", basics.column("sched_arr_hour_local"))

        live = self._live_tables(now)
        parts = [
            basics,
            history_inputs(flight, self.history),
            tracking_inputs(flight, live.legs, live.normal, self.history, self.airports),
        ]
        if live.weather.num_rows:
            parts.append(weather_inputs(flight, live.weather))
        inputs = pd.concat([p.to_pandas() for p in parts], axis=1)
        for column in FEATURES:  # weather missing entirely: the model handles missing values
            if column not in inputs:
                inputs[column] = None
        minutes = self.model.predict(signature_example(inputs[FEATURES], CATEGORICAL))
        row = inputs.iloc[0]
        p10, p50, p90 = (float(minutes[q].iloc[0]) for q in ("p10", "p50", "p90"))
        return {
            "flight": f"{query.carrier}{query.flight_number} {query.origin}-{query.dest}",
            "model_version": self.version,
            "prediction_moment_utc": moment.isoformat(),
            "minutes_late": {"p10": round(p10, 1), "p50": round(p50, 1), "p90": round(p90, 1)},
            "arrival_local": {
                q: (query.arrival_local + timedelta(minutes=m)).isoformat(timespec="minutes")
                for q, m in (("p10", p10), ("p50", p50), ("p90", p90))
            },
            "why": _why(row),
            "notes": notes,
        }


def _number(value: Any) -> float | None:
    return None if value is None or pd.isna(value) else round(float(value), 2)


def _why(row: pd.Series) -> dict[str, Any]:
    """The inputs that move predictions most, in plain words."""
    return {
        "inbound_plane": {
            "status": None if pd.isna(row["inbound_status"]) else row["inbound_status"],
            "turn_buffer_min": _number(row["inbound_buffer_min"]),
            "same_inbound_days_of_7": _number(row["inbound_days_same"]),
        },
        "origin_takeoffs_vs_normal": _number(row["origin_deps_3h_ratio"]),
        "origin_takeoffs_late_min": _number(row["origin_dep_late_3h"]),
        "route_avg_delay_min": _number(row["route_delay_3m"]),
        "origin_thunderstorm": _number(row.get("origin_thunderstorm")),
        "dest_thunderstorm": _number(row.get("dest_thunderstorm")),
        "origin_flight_category": _number(row.get("origin_flight_category")),
        "dest_flight_category": _number(row.get("dest_flight_category")),
    }
