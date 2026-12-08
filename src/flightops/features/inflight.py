"""Live inputs for the in-flight model: the columns gold/inflight_training_set has, for every
plane in the air right now.

Training builds its moments in dbt (dbt/models/gold/inflight_training_set.sql) from finished
days of tracking. Live, every 5 minutes, there is only what has happened so far. The rules are
the same, written a second time here (Python can't run the dbt model), so
flows/check_inflight_parity.py replays past moments through this code and compares them with
the training rows: any difference is training/serving skew, which quietly makes a model worse
live than its test score. Change a rule in one place, change it in the other.

What one run needs:
- positions: raw OpenSky snapshots from window_start(latest_day) up to now. latest_day is the
  newest day already in silver/tracked_flights; the window starts 12 hours (daily.LOOKBACK)
  before the day after it, exactly like the daily job's window for that day, so the legs (and
  the origins found from a plane's previous landing) come out as the daily job will make them.
- history: landed flights of the DEST_HISTORY_DAYS before, for the expected destination. Days
  up to latest_day come from silver/tracked_flights, newer ones from the window's own legs.
- route_air: gold/route_air_time_monthly (the same table training reads).
- airports and airlines: silver reference tables.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd
import pyarrow as pa

from flightops.duck import connect
from flightops.storage import LakeStorage, lake_key
from flightops.tracking.daily import (
    AIRLINES_KEY,
    AIRPORTS_KEY,
    LOOKBACK,
    start_of,
    track_flights,
    tracked_flights_key,
)
from flightops.tracking.segments import clean_positions
from flightops.tracking.tracks import POINT_COLUMNS

# Same as the dbt var bts_lag_months: a moment in month M uses BTS months M-5 .. M-3.
BTS_LAG_MONTHS = 3
# The expected destination looks at the callsign's flights over this many days.
DEST_HISTORY_DAYS = 7
# Landings the history may use (as in training: an ambiguous airport is not a landing).
LANDED = ("seen", "inferred")

ROUTE_AIR_KEY = lake_key("gold", "route_air_time_monthly")
HISTORY_COLUMNS = ["callsign", "origin", "dest", "dest_how", "first_air_time", "landing_time"]


def window_start(latest_day: date) -> datetime:
    """First snapshot time a run needs when silver/tracked_flights goes up to latest_day."""
    return start_of(latest_day + timedelta(days=1)) - LOOKBACK


def history_days(latest_day: date) -> list[date]:
    """silver/tracked_flights days to read: enough to look DEST_HISTORY_DAYS back from now."""
    return [latest_day - timedelta(days=n) for n in range(DEST_HISTORY_DAYS, -1, -1)]


# The newest airborne position of every leg still flying at the end of the snapshots: the
# moment to predict from. Training moments come from the same `smoothed` positions
# (tracks.track_points) with the same rounding (POINT_COLUMNS).
_MOMENTS = f"""
select
    f.icao24,
    f.first_air_time,
    f.callsign,
    f.carrier,
    f.flight_number,
    f.origin,
    f.takeoff_time,
    {POINT_COLUMNS}
from flights f
join smoothed s on s.icao24 = f.icao24 and s.airborne and s.t = f.last_air_time
where f.end_reason = 'still_flying' and f.callsign is not null and f.origin is not null
order by f.icao24
"""

# Mirrors dbt/models/gold/inflight_training_set.sql (dest_guess, usual_air_time, features and
# the final select). Destination traffic is left out: the model doesn't use it.
_FEATURES = f"""
with landed as (
    select callsign, origin, dest, first_air_time, landing_time
    from history
    where dest_how in {LANDED} and landing_time is not null
        and callsign is not null and origin is not null
),

dest_guess as (
    select
        icao24,
        first_air_time,
        arg_max(dest, struct_pack(n := n, last := last)) as expected_dest,
        max(n) as expected_dest_flights
    from (
        select
            m.icao24, m.first_air_time, h.dest,
            count(*) as n,
            max(h.first_air_time) as last
        from moments as m
        join landed as h
            on h.callsign = m.callsign
            and h.origin = m.origin
            and h.landing_time < m.first_air_time
            and h.first_air_time >= m.first_air_time - interval {DEST_HISTORY_DAYS} day
        group by all
    )
    group by all
),

bts_airports as (
    select distinct dest as iata from route_air
),

points as (
    select
        m.*,
        g.expected_dest as dest,
        g.expected_dest_flights,
        a.latitude as dest_lat,
        a.longitude as dest_lon,
        a.tz as dest_tz,
        year(m.position_time) * 12 + month(m.position_time) - 1 as month_index
    from moments as m
    join dest_guess as g using (icao24, first_air_time)
    join bts_airports as b on b.iata = g.expected_dest
    join airports as a on a.iata = g.expected_dest
),

usual_air_time as (
    select t.origin, t.dest, t.month_index, sum(s.total) / sum(s.n) as air_min, sum(s.n) as n
    from (select distinct origin, dest, month_index from points) as t
    join route_air as s
        on s.origin = t.origin and s.dest = t.dest
        and s.month_index between t.month_index - {BTS_LAG_MONTHS} - 2
            and t.month_index - {BTS_LAG_MONTHS}
    group by all
),

features as (
    select
        p.icao24,
        p.first_air_time,
        p.position_time,
        p.callsign,
        p.carrier,
        p.flight_number,
        p.origin,
        p.dest,
        p.expected_dest_flights,
        p.latitude,
        p.longitude,
        p.altitude_m,
        p.speed_ms,
        p.vertical_rate_ms,
        2 * 6371 * asin(sqrt(
            pow(sin(radians(p.dest_lat - p.latitude) / 2), 2)
            + cos(radians(p.latitude)) * cos(radians(p.dest_lat))
            * pow(sin(radians(p.dest_lon - p.longitude) / 2), 2)
        )) as dest_distance_km,
        degrees(atan2(
            sin(radians(p.dest_lon - p.longitude)) * cos(radians(p.dest_lat)),
            cos(radians(p.latitude)) * sin(radians(p.dest_lat))
            - sin(radians(p.latitude)) * cos(radians(p.dest_lat))
            * cos(radians(p.dest_lon - p.longitude))
        )) as dest_bearing_deg,
        p.track_deg,
        p.takeoff_time is not null as takeoff_known,
        epoch(p.position_time - coalesce(p.takeoff_time, p.first_air_time)) / 60
            as minutes_flown,
        u.air_min as route_air_min,
        u.n as route_flights_3m,
        hour(timezone(p.dest_tz, p.position_time)) as dest_hour_local,
        dayofweek(timezone(p.dest_tz, p.position_time)) as dest_weekday_local
    from points as p
    left join usual_air_time as u using (origin, dest, month_index)
)

select
    * exclude (dest_bearing_deg, track_deg),
    abs(((track_deg - dest_bearing_deg + 540) % 360) - 180)::float as heading_off_deg,
    (route_air_min - minutes_flown)::float as route_remaining_min,
    (dest_distance_km / nullif(speed_ms * 0.06, 0))::float as direct_estimate_min
from features
order by icao24
"""


@dataclass(frozen=True)
class Reference:
    """Tables that change rarely (reference data monthly, route air time monthly)."""

    airports: pa.Table
    airlines: pa.Table
    route_air: pa.Table

    @classmethod
    def load(cls, lake: LakeStorage) -> "Reference":
        return cls(
            airports=lake.read_parquet(AIRPORTS_KEY),
            airlines=lake.read_parquet(AIRLINES_KEY),
            route_air=lake.read_parquet(ROUTE_AIR_KEY),
        )


def latest_tracked_day(lake: LakeStorage) -> date:
    """Newest day in silver/tracked_flights."""
    days = [
        date.fromisoformat(key.split("date=")[1].split("/")[0])
        for key in lake.list_keys("silver/tracked_flights/")
    ]
    if not days:
        raise FileNotFoundError("silver/tracked_flights is empty")
    return max(days)


def load_history(lake: LakeStorage, latest_day: date) -> pa.Table:
    """Flights of the history days that are already in silver (missing days are skipped)."""
    keys = [tracked_flights_key(day) for day in history_days(latest_day)]
    keys = [key for key in keys if lake.exists(key)]
    return lake.read_parquet_many(keys, columns=HISTORY_COLUMNS)


def history_key(latest_day: date) -> str:
    return lake_key("silver", "dest_history", date=latest_day.isoformat())


def cached_history(lake: LakeStorage, latest_day: date) -> pa.Table:
    """load_history, landed flights only, saved once per latest_day: 8 days of tracked flights
    are ~100 MB to read, their landed rows in these columns ~10 MB."""
    key = history_key(latest_day)
    if lake.exists(key):
        return lake.read_parquet(key)
    history = load_history(lake, latest_day)
    con = connect()
    con.register("history", history)
    landed = con.sql(
        f"select * from history where dest_how in {LANDED} and landing_time is not null"
    ).to_arrow_table()
    lake.write_parquet(key, landed, overwrite=True)
    return landed


def current_moments(positions: pa.Table, flights: pa.Table) -> pa.Table:
    """The newest position of every plane still flying, with its flight's identity."""
    con = connect()
    clean_positions(con, positions)
    con.register("flights", flights)
    return con.sql(_MOMENTS).to_arrow_table()


def build_features(
    moments: pa.Table, history: pa.Table, airports: pa.Table, route_air: pa.Table
) -> pa.Table:
    """Model inputs for each moment whose expected destination is a BTS airport. Planes with no
    destination guess are left out, as in training."""
    con = connect()
    con.register("moments", moments)
    con.register("history", history)
    con.register("airports", airports)
    con.register("route_air", route_air)
    return con.sql(_FEATURES).to_arrow_table()


def live_features(
    positions: pa.Table,
    stored_history: pa.Table,
    reference: Reference,
    latest_day: date,
    flights: pa.Table | None = None,
) -> pa.Table:
    """Everything above in one call. `positions` must start at window_start(latest_day);
    `stored_history` is load_history(lake, latest_day); `flights` is
    track_flights(positions, ...) if the caller already has it."""
    if flights is None:
        flights = track_flights(positions, reference.airports, reference.airlines)
    con = connect()
    con.register("stored", stored_history)
    con.register("flights", flights)
    # legs that started after the stored days come from the window (never both: no doubles)
    history = con.sql(
        f"""
        select {", ".join(HISTORY_COLUMNS)} from stored
        union all by name
        select {", ".join(HISTORY_COLUMNS)} from flights where first_air_time >= $since
        """,
        params={"since": start_of(latest_day + timedelta(days=1))},
    ).to_arrow_table()
    moments = current_moments(positions, flights)
    return build_features(moments, history, reference.airports, reference.route_air)


# --- destination weather (same rules as training: the latest report 10+ minutes old) ---

DEST_WEATHER_COLUMNS = [
    "dest_wx_age_min", "dest_flight_category", "dest_category_change_3h", "dest_thunderstorm",
    "dest_snow_or_ice", "dest_wind_kt", "dest_gust_kt",
]  # fmt: skip


def live_weather_reports(lake: LakeStorage, now: datetime) -> pa.Table:
    """Airport weather reports from the live feed for today and yesterday (UTC): enough for
    the report before the moment and the one 3 hours before that."""
    from flightops.ingestion.live_weather import silver_key

    keys = [silver_key(day) for day in (now.date() - timedelta(days=1), now.date())]
    keys = [key for key in keys if lake.exists(key)]
    return lake.read_parquet_many(keys) if keys else pa.table({})


def with_dest_weather(features: pd.DataFrame, reports: pa.Table) -> pd.DataFrame:
    """features plus DEST_WEATHER_COLUMNS at each moment's expected destination, computed by
    the pre-departure lookup's weather rules (training_set and inflight_training_set use the
    same ones). No reports at all: the columns are empty, which the model handles."""
    from flightops.features.predep import weather_inputs

    out = features.copy()
    if not reports.num_rows or out.empty:
        for column in DEST_WEATHER_COLUMNS:
            out[column] = pd.Series(float("nan"), index=out.index, dtype="float64")
        return out
    moments = pa.Table.from_pandas(
        out[["origin", "dest"]].assign(prediction_time=out["position_time"]),
        preserve_index=False,
    )
    weather = weather_inputs(moments, reports).select(DEST_WEATHER_COLUMNS).to_pandas()
    for column in DEST_WEATHER_COLUMNS:
        out[column] = weather[column].to_numpy()
    return out
