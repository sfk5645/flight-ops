"""Live inputs for the pre-departure model, built the way gold/training_set builds them.

Built in steps (Phase 5, Nov 2026); so far:
- delay history: route, flight, airline and airport-hour delays from the BTS months published
  by prediction time, from gold/delay_history_monthly (dbt) with the formulas of
  dbt/macros/history.sql and the rounding of training_set's final select.
  flows/check_predep_inputs.py recomputes training rows with this code and compares.
- airport traffic, today's lateness and the inbound aircraft, from our own tracking
  (tracking_inputs). Training computed them from BTS records (actual takeoff = departure +
  taxi-out, landing = arrival - taxi-in, the plane from its tail number); live they come from
  tracked legs of the same 12 BTS airlines, with the same windows and rules. Known
  differences, to be measured once BTS publishes months we also tracked:
    - tracking finds ~90% of flights, so counts run lower (the ratio to normal, with normal
      also from tracking, is comparable);
    - a leg whose takeoff wasn't seen (it appeared in the air) is timed from its first
      sighting, a few minutes late, the same way every day;
    - a landing is only declared ~20 minutes after the last sighting when it wasn't seen;
    - callsign numbers of some regional airlines differ from their BTS flight numbers.

Legs come from silver/tracked_flights (finished days, cached per latest day in
silver/recent_legs) plus silver/live_legs (everything since, rewritten by predict_live every
5 minutes), never both for the same leg.
"""

from datetime import date, timedelta

import pyarrow as pa

from flightops.duck import connect
from flightops.features.inflight import BTS_LAG_MONTHS, LANDED
from flightops.storage import LakeStorage, lake_key
from flightops.tracking.daily import start_of, tracked_flights_key

HISTORY_KEY = lake_key("gold", "delay_history_monthly")
LIVE_LEGS_KEY = lake_key("silver", "live_legs")
LEG_COLUMNS = ["icao24", "callsign", "carrier", "flight_number", "origin", "dest", "dest_how",
               "first_air_time", "takeoff_time", "landing_time"]  # fmt: skip
# today's lateness compares with the previous 7 days; legs a day older still give the plane's
# previous leg
RECENT_DAYS = 8
# normal traffic: average over the same local weekday and hour in this many tracked days
NORMAL_DAYS = 28

# kind -> how a flight's columns match the table's key columns
_KINDS = {
    "route": {"origin": "origin", "dest": "dest"},
    "flight": {
        "carrier": "carrier", "flight_number": "flight_number", "origin": "origin", "dest": "dest",
    },
    "carrier": {"carrier": "carrier"},
    "origin_hour": {"origin": "origin", "hour_local": "sched_dep_hour_local"},
    "dest_hour": {"dest": "dest", "hour_local": "sched_arr_hour_local"},
}  # fmt: skip

HISTORY_COLUMNS = [
    "route_flights_3m", "route_delay_1m", "route_delay_3m", "route_late15_3m",
    "flight_flights_3m", "flight_delay_3m", "flight_late15_3m",
    "carrier_delay_1m", "carrier_delay_3m", "carrier_late15_3m",
    "origin_hour_dep_delay_3m", "dest_hour_arr_delay_3m",
]  # fmt: skip


def _stats(kind: str) -> str:
    """Per flight row: n_3m, avg_1m, avg_3m, late15_3m from the published months (macro
    delay_history: months M-lag-2 .. M-lag; the 1-month average is month M-lag)."""
    match = " and ".join(f"s.{table} = f.{flight}" for table, flight in _KINDS[kind].items())
    lag = BTS_LAG_MONTHS
    return f"""
    {kind} as (
        select
            f.row_id,
            sum(s.n) as n_3m,
            sum(s.total) filter (where s.month_index = f.month_index - {lag})
                / sum(s.n) filter (where s.month_index = f.month_index - {lag}) as avg_1m,
            sum(s.total) / sum(s.n) as avg_3m,
            sum(s.late15) / sum(s.n) as late15_3m
        from flights as f
        join history as s
            on s.kind = '{kind}' and {match}
            and s.month_index between f.month_index - {lag} - 2 and f.month_index - {lag}
        group by f.row_id
    )"""


_HISTORY = f"""
with {", ".join(_stats(kind) for kind in _KINDS)}
select
    f.row_id,
    route.n_3m as route_flights_3m,
    round(route.avg_1m, 1)::float as route_delay_1m,
    round(route.avg_3m, 1)::float as route_delay_3m,
    round(route.late15_3m, 3)::float as route_late15_3m,
    flight.n_3m as flight_flights_3m,
    round(flight.avg_3m, 1)::float as flight_delay_3m,
    round(flight.late15_3m, 3)::float as flight_late15_3m,
    round(carrier.avg_1m, 1)::float as carrier_delay_1m,
    round(carrier.avg_3m, 1)::float as carrier_delay_3m,
    round(carrier.late15_3m, 3)::float as carrier_late15_3m,
    round(origin_hour.avg_3m, 1)::float as origin_hour_dep_delay_3m,
    round(dest_hour.avg_3m, 1)::float as dest_hour_arr_delay_3m
from flights as f
{" ".join(f"left join {kind} using (row_id)" for kind in _KINDS)}
order by f.row_id
"""


def history_inputs(flights: pa.Table, history: pa.Table) -> pa.Table:
    """The 12 delay-history inputs for each flight, in input order.

    `flights` needs carrier, flight_number, origin, dest, sched_dep_hour_local,
    sched_arr_hour_local and month_index (year * 12 + month - 1 of the flight's date);
    `history` is gold/delay_history_monthly."""
    con = connect()
    con.register("input", _numbered(flights))
    con.execute("create temp table flights as select * from input")
    con.register("history", history)
    return con.sql(_HISTORY).to_arrow_table().drop_columns(["row_id"])


def _numbered(flights: pa.Table) -> pa.Table:
    """Add row_id = input position. Numbering inside DuckDB (row_number() over ()) isn't
    guaranteed to follow input order, which silently attached inputs to the wrong flights."""
    return flights.append_column("row_id", pa.array(range(flights.num_rows), pa.int64()))


TRACKING_COLUMNS = [
    "origin_deps_3h", "origin_deps_3h_normal", "origin_deps_3h_ratio",
    "dest_arrs_3h", "dest_arrs_3h_normal", "dest_arrs_3h_ratio",
    "origin_dep_late_3h", "origin_dep_late15_3h", "dest_arr_late_3h", "dest_arr_late15_3h",
    "carrier_dep_late_3h", "carrier_dep_late15_3h",
    "inbound_days_same", "inbound_status", "inbound_buffer_min",
]  # fmt: skip


def recent_legs_key(latest_day: date) -> str:
    return lake_key("silver", "recent_legs", date=latest_day.isoformat())


def recent_legs(lake: LakeStorage, latest_day: date) -> pa.Table:
    """Legs of the RECENT_DAYS stored days up to latest_day (airline flights only), cached."""
    key = recent_legs_key(latest_day)
    if lake.exists(key):
        return lake.read_parquet(key)
    keys = [tracked_flights_key(latest_day - timedelta(days=n)) for n in range(RECENT_DAYS)]
    legs = lake.read_parquet_many([k for k in keys if lake.exists(k)], columns=LEG_COLUMNS)
    legs = legs.filter(pa.compute.is_valid(legs.column("carrier")))
    lake.write_parquet(key, legs, overwrite=True)
    return legs


def combine_legs(stored: pa.Table, live: pa.Table, latest_day: date) -> pa.Table:
    """Stored days plus live legs that started after them (never the same leg twice)."""
    con = connect()
    con.register("stored", stored)
    con.register("live", live)
    columns = ", ".join(LEG_COLUMNS)
    return con.sql(
        f"""
        select {columns} from stored
        union all by name
        select {columns} from live
        where carrier is not null and first_air_time >= $since
        """,
        params={"since": start_of(latest_day + timedelta(days=1))},
    ).to_arrow_table()


# Legs prepared once: departure moment (takeoff, or first sighting when the takeoff wasn't
# seen), landing (only a seen or inferred one), local departure date (BTS dates flights by
# their local departure day), times of day in UTC minutes (as training: epoch // 60 % 1440),
# and the same plane's previous and next leg.
_LEGS = f"""
create temp table legs as
with base as (
    select
        l.*,
        coalesce(l.takeoff_time, l.first_air_time) as dep_time,
        case when l.dest_how in {LANDED} then l.landing_time end as land_time
    from raw_legs as l
    where l.carrier in (select carrier from bts_carriers)
)
select
    b.*,
    timezone(o.tz, b.dep_time)::date as dep_date,
    (epoch(b.dep_time)::bigint // 60 % 1440)::integer as dep_tod,
    (epoch(b.land_time)::bigint // 60 % 1440)::integer as land_tod,
    lag(b.carrier) over w as prev_carrier,
    lag(b.flight_number) over w as prev_number,
    lag(b.origin) over w as prev_origin,
    lag(b.dest) over w as prev_dest,
    lag(b.dep_time) over w as prev_dep,
    lag(b.land_time) over w as prev_land,
    lead(b.dep_time) over w as next_dep
from base as b
left join airports as o on o.iata = b.origin
window w as (partition by b.icao24 order by b.dep_time)
"""

# Per leg: how late it took off / landed vs the same flight's (carrier, number, origin / dest)
# times of day over the 7 days before (median, >= 3 of them, wrapped at midnight, capped
# -60..240): training_set's `lateness`.
_LATENESS = """
create temp table lateness as
with dep as (
    select l.icao24, l.dep_time,
        case when count(u.dep_tod) >= 3 then least(greatest(
            median(((l.dep_tod - u.dep_tod + 720) % 1440 + 1440) % 1440 - 720), -60), 240)
        end as dep_late
    from legs as l
    left join legs as u
        on u.carrier = l.carrier and u.flight_number = l.flight_number
        and u.origin = l.origin
        and u.dep_date between l.dep_date - 7 and l.dep_date - 1
    where l.dep_time >= $first_window
    group by l.icao24, l.dep_time, l.dep_tod
),
arr as (
    select l.icao24, l.dep_time,
        case when count(u.land_tod) >= 3 and l.land_tod is not null then least(greatest(
            median(((l.land_tod - u.land_tod + 720) % 1440 + 1440) % 1440 - 720), -60), 240)
        end as arr_late
    from legs as l
    left join legs as u
        on u.carrier = l.carrier and u.flight_number = l.flight_number
        and u.dest = l.dest and u.land_tod is not null
        and u.dep_date between l.dep_date - 7 and l.dep_date - 1
    where l.land_time >= $first_window
    group by l.icao24, l.dep_time, l.land_tod
)
select l.icao24, l.dep_time, l.carrier, l.origin, l.dest, l.land_time, d.dep_late, a.arr_late
from legs as l
left join dep as d using (icao24, dep_time)
left join arr as a using (icao24, dep_time)
where l.dep_time >= $first_window or l.land_time >= $first_window
"""

# The prediction hour H = the hour of the prediction time; the window is the 3 whole hours
# before it. Landings count only once known by the prediction time.
_TRAFFIC = """
select
    t.row_id,
    count(*) filter (where m.origin = t.origin and m.dep_time >= t.window_start
        and m.dep_time < t.window_end) as deps,
    count(*) filter (where m.dest = t.dest and m.land_time >= t.window_start
        and m.land_time < t.window_end and m.land_time <= t.prediction_time) as arrs,
    avg(m.dep_late) filter (where m.origin = t.origin and m.dep_time >= t.window_start
        and m.dep_time < t.window_end) as dep_late,
    count_if(m.dep_late > 15 and m.origin = t.origin and m.dep_time >= t.window_start
        and m.dep_time < t.window_end)
        / nullif(count(m.dep_late) filter (where m.origin = t.origin
            and m.dep_time >= t.window_start and m.dep_time < t.window_end), 0) as dep_late15,
    avg(m.arr_late) filter (where m.dest = t.dest and m.land_time >= t.window_start
        and m.land_time < t.window_end and m.land_time <= t.prediction_time) as arr_late,
    count_if(m.arr_late > 15 and m.dest = t.dest and m.land_time >= t.window_start
        and m.land_time < t.window_end and m.land_time <= t.prediction_time)
        / nullif(count(m.arr_late) filter (where m.dest = t.dest
            and m.land_time >= t.window_start and m.land_time < t.window_end
            and m.land_time <= t.prediction_time), 0) as arr_late15,
    avg(m.dep_late) filter (where m.carrier = t.carrier and m.dep_time >= t.window_start
        and m.dep_time < t.window_end) as carrier_late,
    count_if(m.dep_late > 15 and m.carrier = t.carrier and m.dep_time >= t.window_start
        and m.dep_time < t.window_end)
        / nullif(count(m.dep_late) filter (where m.carrier = t.carrier
            and m.dep_time >= t.window_start and m.dep_time < t.window_end), 0)
        as carrier_late15
from targets as t
left join lateness as m
    on (m.origin = t.origin or m.dest = t.dest or m.carrier = t.carrier)
    and ((m.dep_time >= t.window_start and m.dep_time < t.window_end)
        or (m.land_time >= t.window_start and m.land_time < t.window_end))
group by t.row_id
"""

# Inbound aircraft: int_inbound.sql with tracking in place of BTS tail numbers.
_INBOUND = f"""
with pairs as (
    -- per day: this flight and the flight that brought its plane in (the plane's previous leg
    -- landed at this origin before this leg took off: fct_rotations' chain_ok)
    select carrier, flight_number, origin, dest, dep_date as day,
        prev_carrier as in_carrier, prev_number as in_number, prev_origin as in_origin,
        min(dep_time) as first_takeoff, min(prev_dep) as in_takeoff
    from legs
    where prev_dest = origin and prev_land is not null and prev_land <= dep_time
        and prev_carrier is not null and prev_number is not null and prev_origin is not null
    group by all
),
candidates as (
    select t.row_id, t.prediction_time, t.origin, t.flight_date,
        p.in_carrier, p.in_number, p.in_origin,
        count(*) as days,
        max(p.day) as last_day,
        to_timestamp(avg(epoch(p.in_takeoff) + (t.flight_date - p.day) * 86400)) as usual_takeoff
    from targets as t
    join pairs as p
        on p.carrier = t.carrier and p.flight_number = t.flight_number
        and p.origin = t.origin and p.dest = t.dest
        and p.day between t.flight_date - 7 and t.flight_date - 1
        and p.first_takeoff < t.prediction_time
    group by all
),
candidate_legs as (
    -- each candidate's latest leg that took off before prediction time (today's if within 18 h)
    select c.*, l.dep_time, l.land_time, l.dest as landed_at, l.next_dep
    from candidates as c
    left join legs as l
        on l.carrier = c.in_carrier and l.flight_number = c.in_number
        and l.origin = c.in_origin and l.dep_time <= c.prediction_time
    qualify row_number() over (
        partition by c.row_id, c.in_carrier, c.in_number, c.in_origin
        order by l.dep_time desc nulls last
    ) = 1
),
candidate_today as (
    select *,
        dep_time > prediction_time - interval 18 hour as seen,
        case when seen then dep_time end as takeoff_utc,
        -- a landing tracking hasn't seen yet (or ever) leaves it in the air
        case when seen and land_time <= prediction_time then land_time end as landing_utc,
        case when seen then landed_at end as landed_place,
        case when seen then next_dep end as next_takeoff_utc
    from candidate_legs
),
guess as (
    select row_id,
        arg_max(
            struct_pack(days, in_origin, takeoff_utc, landing_utc),
            struct_pack(
                usable := not coalesce(
                    landing_utc <= prediction_time
                    and (landed_place <> origin or next_takeoff_utc <= prediction_time),
                    false
                ),
                on_time := not (
                    takeoff_utc is null and usual_takeoff < prediction_time - interval 30 minute
                ),
                days, last_day,
                tiebreak := hash(in_carrier, in_number, in_origin)
            )
        ) as top
    from candidate_today
    group by row_id
),
typical as (
    select g.row_id,
        (select sum(s.total) / sum(s.n) from history as s
         where s.kind = 'air_time' and s.origin = g.top.in_origin and s.dest = t.origin
            and s.month_index between t.month_index - {BTS_LAG_MONTHS} - 2
                and t.month_index - {BTS_LAG_MONTHS}) as air_min,
        (select sum(s.total) / sum(s.n) from history as s
         where s.kind = 'taxi_in' and s.dest = t.origin
            and s.month_index between t.month_index - {BTS_LAG_MONTHS} - 2
                and t.month_index - {BTS_LAG_MONTHS}) as taxi_in_min
    from guess as g
    join targets as t using (row_id)
)
select
    t.row_id,
    g.top.days as inbound_days_same,
    case
        when g.row_id is null then null
        when g.top.takeoff_utc is null then 'not_seen'
        when g.top.landing_utc is not null then 'landed'
        else 'airborne'
    end as inbound_status,
    case
        when g.row_id is null then null
        when g.top.takeoff_utc is null then epoch(t.prediction_time) + x.air_min * 60
        when g.top.landing_utc is not null then epoch(g.top.landing_utc)
        else greatest(epoch(t.prediction_time), epoch(g.top.takeoff_utc) + x.air_min * 60)
    end as expected_landing_s,
    round((epoch(t.sched_dep_utc) - expected_landing_s) / 60 - x.taxi_in_min)::integer
        as inbound_buffer_min
from targets as t
left join guess as g using (row_id)
left join typical as x using (row_id)
"""

_TRACKING = """
select
    t.row_id,
    r.deps as origin_deps_3h,
    round(o.deps_3h_normal, 1)::float as origin_deps_3h_normal,
    round(r.deps / nullif(o.deps_3h_normal, 0), 3)::float as origin_deps_3h_ratio,
    r.arrs as dest_arrs_3h,
    round(d.arrs_3h_normal, 1)::float as dest_arrs_3h_normal,
    round(r.arrs / nullif(d.arrs_3h_normal, 0), 3)::float as dest_arrs_3h_ratio,
    round(r.dep_late, 1)::float as origin_dep_late_3h,
    round(r.dep_late15, 3)::float as origin_dep_late15_3h,
    round(r.arr_late, 1)::float as dest_arr_late_3h,
    round(r.arr_late15, 3)::float as dest_arr_late15_3h,
    round(r.carrier_late, 1)::float as carrier_dep_late_3h,
    round(r.carrier_late15, 3)::float as carrier_dep_late15_3h,
    i.inbound_days_same,
    i.inbound_status,
    i.inbound_buffer_min
from targets as t
left join traffic as r using (row_id)
left join normal as o
    on o.airport = t.origin and o.weekday_local = t.origin_weekday and o.hour_local = t.origin_hour
left join normal as d
    on d.airport = t.dest and d.weekday_local = t.dest_weekday and d.hour_local = t.dest_hour
left join inbound as i using (row_id)
order by t.row_id
"""


def tracking_inputs(
    flights: pa.Table,
    legs: pa.Table,
    normal: pa.Table,
    history: pa.Table,
    airports: pa.Table,
) -> pa.Table:
    """Traffic, today's lateness and inbound-aircraft inputs (TRACKING_COLUMNS), in input order.

    `flights`: carrier, flight_number, origin, dest, sched_dep_utc, prediction_time,
    flight_date (local departure date), month_index. `legs`: combine_legs(...). `normal`:
    traffic_normal(...). `history`: gold/delay_history_monthly."""
    con = connect()
    con.register("input", _numbered(flights))
    con.register("raw_legs", legs)
    con.register("normal", normal)
    con.register("history", history)
    con.register("airports", airports)
    con.execute(
        "create temp table bts_carriers as "
        "select distinct carrier from history where kind = 'carrier'"
    )
    con.execute(
        """
        create temp table targets as
        select
            i.*,
            date_trunc('hour', i.prediction_time) as window_end,
            date_trunc('hour', i.prediction_time) - interval 3 hour as window_start,
            isodow(timezone(o.tz, date_trunc('hour', i.prediction_time))) as origin_weekday,
            hour(timezone(o.tz, date_trunc('hour', i.prediction_time))) as origin_hour,
            isodow(timezone(d.tz, date_trunc('hour', i.prediction_time))) as dest_weekday,
            hour(timezone(d.tz, date_trunc('hour', i.prediction_time))) as dest_hour
        from input as i
        left join airports as o on o.iata = i.origin
        left join airports as d on d.iata = i.dest
        """
    )
    con.execute(_LEGS)
    first_window = con.execute("select min(window_start) from targets").fetchone()
    con.execute(_LATENESS, {"first_window": first_window[0] if first_window else None})
    con.execute(f"create temp table traffic as {_TRAFFIC}")
    con.execute(f"create temp table inbound as {_INBOUND}")
    return con.sql(_TRACKING).to_arrow_table().drop_columns(["row_id"])


def traffic_normal_key(latest_day: date) -> str:
    return lake_key("silver", "traffic_normal", date=latest_day.isoformat())


# Normal traffic: per airport, local weekday and hour H, the average number of takeoffs
# (landings) in the 3 whole hours before H. Training took it from BTS months; live it comes from
# tracking, the same source as the live count, so the ratio stays comparable.
_NORMAL = f"""
with legs as (
    select
        origin,
        dest,
        coalesce(takeoff_time, first_air_time) as dep_time,
        case when dest_how in {LANDED} then landing_time end as land_time
    from raw_legs
    where carrier in (select carrier from bts_carriers)
),
moves as (
    select origin as airport, date_trunc('hour', dep_time) as hour_utc, 1 as deps, 0 as arrs
    from legs
    where origin is not null and dep_time >= $start and dep_time < $end
    union all
    select dest, date_trunc('hour', land_time), 0, 1
    from legs
    where dest is not null and land_time >= $start and land_time < $end
),
hourly as (
    select airport, hour_utc, sum(deps) as deps, sum(arrs) as arrs from moves group by all
),
grid as (
    select a.airport, a.tz, unnest(range($start, $end, interval 1 hour)) as hour_utc
    from (
        select distinct h.airport, ap.tz
        from hourly as h
        join airports as ap on ap.iata = h.airport
    ) as a
),
counts as (
    select
        g.airport,
        g.tz,
        g.hour_utc,
        sum(coalesce(h.deps, 0)) over w as deps_3h,
        sum(coalesce(h.arrs, 0)) over w as arrs_3h
    from grid as g
    left join hourly as h using (airport, hour_utc)
    window w as (
        partition by g.airport order by g.hour_utc rows between 3 preceding and 1 preceding
    )
)
select
    airport,
    isodow(timezone(tz, hour_utc)) as weekday_local,
    hour(timezone(tz, hour_utc)) as hour_local,
    avg(deps_3h) as deps_3h_normal,
    avg(arrs_3h) as arrs_3h_normal,
    count(*) as hours
from counts
where hour_utc >= $start + interval 3 hour
group by all
order by all
"""


def traffic_normal(legs: pa.Table, airports: pa.Table, bts_carriers: list[str],
                   first_day: date, last_day: date) -> pa.Table:  # fmt: skip
    """Normal 3-hour takeoff and landing counts from tracked legs of first_day..last_day."""
    con = connect()
    con.register("raw_legs", legs)
    con.register("airports", airports)
    con.register("bts_carriers", pa.table({"carrier": bts_carriers}))
    return con.sql(
        _NORMAL,
        params={"start": start_of(first_day), "end": start_of(last_day + timedelta(days=1))},
    ).to_arrow_table()


def cached_traffic_normal(
    lake: LakeStorage, latest_day: date, airports: pa.Table, bts_carriers: list[str]
) -> pa.Table:
    """traffic_normal over the NORMAL_DAYS stored days up to latest_day, cached per day."""
    key = traffic_normal_key(latest_day)
    if lake.exists(key):
        return lake.read_parquet(key)
    days = [latest_day - timedelta(days=n) for n in range(NORMAL_DAYS)]
    keys = [k for k in (tracked_flights_key(d) for d in days) if lake.exists(k)]
    legs = lake.read_parquet_many(keys, columns=LEG_COLUMNS)
    first = min(date.fromisoformat(k.split("date=")[1][:10]) for k in keys)
    normal = traffic_normal(legs, airports, bts_carriers, first, latest_day)
    lake.write_parquet(key, normal, overwrite=True)
    return normal


def bts_carriers(history: pa.Table) -> list[str]:
    con = connect()
    con.register("history", history)
    rows = con.sql("select distinct carrier from history where kind = 'carrier' order by 1")
    return [r[0] for r in rows.fetchall()]


# --- the flight itself (from what the user enters) and weather at both airports ---

HOLIDAYS_KEY = lake_key("gold", "us_holidays")

FLIGHT_COLUMNS = [
    "carrier", "origin", "dest", "distance_mi", "sched_elapsed_min", "sched_dep_hour_local",
    "sched_arr_hour_local", "sched_dep_weekday_local", "month_of_year", "days_to_holiday",
]  # fmt: skip

# Times are the scheduled ones, in UTC (the lookup converts the user's local times). BTS's
# distance is the same for every flight of a route; a route BTS never flew gets none.
_FLIGHT = """
with dated as (
    select
        f.*,
        timezone(o.tz, f.sched_dep_utc)::date as local_date,
        hour(timezone(o.tz, f.sched_dep_utc)) as dep_hour,
        isodow(timezone(o.tz, f.sched_dep_utc)) as dep_weekday,
        hour(timezone(d.tz, f.sched_arr_utc)) as arr_hour
    from flights as f
    left join airports as o on o.iata = f.origin
    left join airports as d on d.iata = f.dest
),
distance as (
    select origin, dest, arg_max(total / n, month_index) as distance_mi
    from history
    where kind = 'distance'
    group by all
),
holiday as (
    select d.row_id, arg_min(h.holiday_date - d.local_date, abs(h.holiday_date - d.local_date))
        as days_to_holiday
    from dated as d
    cross join holidays as h
    group by d.row_id
)
select
    d.row_id,
    d.carrier,
    d.origin,
    d.dest,
    x.distance_mi,
    (epoch(d.sched_arr_utc - d.sched_dep_utc) // 60)::integer as sched_elapsed_min,
    d.dep_hour as sched_dep_hour_local,
    d.arr_hour as sched_arr_hour_local,
    d.dep_weekday as sched_dep_weekday_local,
    month(d.local_date) as month_of_year,
    h.days_to_holiday
from dated as d
left join distance as x using (origin, dest)
left join holiday as h using (row_id)
order by d.row_id
"""

WEATHER_COLUMNS = [
    f"{end}_{name}"
    for end in ("origin", "dest")
    for name in (
        "wx_age_min",
        "flight_category",
        "category_change_3h",
        "thunderstorm",
        "snow_or_ice",
        "wind_kt",
        "gust_kt",
    )  # fmt: skip
]

# training_set's weather_now: the latest report observed >= 10 minutes before prediction time
# and the one 3 hours before that; values only from a report under 3 hours old.
_WEATHER_ENDS = "\n".join(
    f"""
    asof left join weather as {end}_now
        on {end}_now.airport = f.{end} and {end}_now.observed_utc <= f.known_by
    asof left join weather as {end}_before
        on {end}_before.airport = f.{end} and {end}_before.observed_utc <= f.known_by_3h"""
    for end in ("origin", "dest")
)
_WEATHER_VALUES = ",\n".join(
    f"""
    date_diff('minute', {e}_now.observed_utc, f.prediction_time) as {e}_wx_age_min,
    case when {e}_now.observed_utc > f.known_by - interval 3 hour then {e}_now.category end
        as {e}_flight_category,
    case when {e}_now.observed_utc > f.known_by - interval 3 hour
        then {e}_now.category - case when {e}_before.observed_utc > f.known_by_3h - interval 3 hour
            then {e}_before.category end end as {e}_category_change_3h,
    case when {e}_now.observed_utc > f.known_by - interval 3 hour then {e}_now.thunderstorm end
        as {e}_thunderstorm,
    case when {e}_now.observed_utc > f.known_by - interval 3 hour then {e}_now.snow_or_ice end
        as {e}_snow_or_ice,
    case when {e}_now.observed_utc > f.known_by - interval 3 hour then {e}_now.wind_kt end
        as {e}_wind_kt,
    case when {e}_now.observed_utc > f.known_by - interval 3 hour then {e}_now.gust_kt end
        as {e}_gust_kt"""
    for e in ("origin", "dest")
)
_WEATHER = f"""
with weather as (
    select
        airport,
        observed_utc,
        case flight_category
            when 'VFR' then 0 when 'MVFR' then 1 when 'IFR' then 2 when 'LIFR' then 3
        end::tinyint as category,
        thunderstorm,
        snow_or_ice,
        wind_kt,
        gust_kt
    from reports
),
f as (
    select row_id, origin, dest, prediction_time,
        prediction_time - interval 10 minute as known_by,
        prediction_time - interval 10 minute - interval 3 hour as known_by_3h
    from flights
)
select f.row_id, {_WEATHER_VALUES}
from f
{_WEATHER_ENDS}
order by f.row_id
"""


def flight_inputs(
    flights: pa.Table, history: pa.Table, holidays: pa.Table, airports: pa.Table
) -> pa.Table:
    """FLIGHT_COLUMNS for flights with carrier, flight_number, origin, dest, sched_dep_utc and
    sched_arr_utc, in input order."""
    con = connect()
    con.register("flights", _numbered(flights))
    con.register("history", history)
    con.register("holidays", holidays)
    con.register("airports", airports)
    return con.sql(_FLIGHT).to_arrow_table().drop_columns(["row_id"])


def weather_inputs(flights: pa.Table, reports: pa.Table) -> pa.Table:
    """WEATHER_COLUMNS for flights with origin, dest and prediction_time, from airport weather
    reports in silver's shape (silver/airport_weather or silver/airport_weather_live)."""
    con = connect()
    con.register("flights", _numbered(flights))
    con.register("reports", reports)
    return con.sql(_WEATHER).to_arrow_table().drop_columns(["row_id"])
