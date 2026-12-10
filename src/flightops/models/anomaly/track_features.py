"""Numbers that describe the shape of one flight's path, for the Isolation Forest.

From a finished flight's track points (silver/track_points: one position every 15 minutes) and
its airports. Each feature is something a normal airline flight keeps within a typical range:

  duration_min          takeoff to landing (only flights whose takeoff was seen or inferred)
  route_km              great-circle distance origin -> destination
  path_ratio            distance flown along the points (origin -> points -> destination) /
                        route_km: 1.0-1.1 is a normal route; detours, holding and circling
                        push it up
  max_detour_km         the furthest any point is "off the way": how much longer
                        origin -> point -> destination is than the direct route
  turn_deg_per_hour     total heading change between points per hour of flight: straight
                        routes turn little, circling and zig-zags a lot
  climb_descent_cycles  times the plane descended 1,000 m+ and then climbed 1,000 m+ again
                        mid-flight (a missed approach, a hold at lower levels, a return)
  low_far_km            furthest from the destination it was seen below 3,000 m after first
                        reaching cruise: descending far from the destination (a diversion,
                        an emergency descent)
  max_altitude_m, mean_speed_ms, speed_spread   how high and fast, and how much the speed
                        changed (sd / mean)

Only airline flights (an airline-style callsign: training, survey and military flights fly odd
shapes on purpose) that climbed above MIN_CRUISE_M (Dec 10 review: all 4 false flags were
flight-school and small planes with airline-style callsigns, none above 3,100 m), of 30+
minutes, with both airports known and at least 3 points; positions every 15 minutes miss
short manoeuvres, so these describe the whole flight's shape. Flights
with impossible values (above 15.5 km, or faster than 320 m/s on average) are position
glitches, not unusual flights, and are left out.
"""

import pyarrow as pa

from flightops.duck import connect
from flightops.tracking.geo import distance_m

MIN_DURATION_MIN = 30
MAX_ALTITUDE_M = 15_500  # business jets' ceiling
MAX_SPEED_MS = 320
MIN_CRUISE_M = 3500  # lower all flight: training and small planes, not airliners
MIN_POINTS = 3
LOW_M = 3000
CYCLE_M = 1000

FEATURES = [
    "duration_min", "route_km", "path_ratio", "max_detour_km", "turn_deg_per_hour",
    "climb_descent_cycles", "low_far_km", "max_altitude_m", "mean_speed_ms", "speed_spread",
]  # fmt: skip

_D = distance_m  # shorthand inside the SQL below

_FEATURES = f"""
with f as (
    select fl.icao24, fl.first_air_time, fl.callsign, fl.origin, fl.dest,
        fl.takeoff_time as start_time, fl.landing_time,
        o.latitude as olat, o.longitude as olon, d.latitude as dlat, d.longitude as dlon
    from flights as fl
    join airports as o on o.iata = fl.origin
    join airports as d on d.iata = fl.dest
    where fl.dest_how in ('seen', 'inferred') and fl.landing_time is not null
        and fl.origin is not null and fl.airline_icao is not null
        -- takeoff seen (or inferred from the climb-out): a flight first seen mid-ocean would
        -- look short and skew its route's usual duration
        and fl.takeoff_time is not null and fl.origin_how in ('seen', 'inferred')
        and fl.landing_time - fl.takeoff_time >= interval {MIN_DURATION_MIN} minute
),
p as (
    select t.icao24, t.first_air_time, t.position_time, t.latitude, t.longitude,
        t.altitude_m, t.speed_ms, t.track_deg,
        f.olat, f.olon, f.dlat, f.dlon,
        lag(t.latitude) over w as plat, lag(t.longitude) over w as plon,
        lag(t.track_deg) over w as ptrack,
        max(t.altitude_m) over (w rows between unbounded preceding and current row) as cruise_so_far
    from points as t
    join f using (icao24, first_air_time)
    window w as (partition by t.icao24, t.first_air_time order by t.position_time)
),
-- altitude turning points: a descent of 1,000 m+ followed by a climb of 1,000 m+
alt as (
    select icao24, first_air_time, position_time, altitude_m,
        altitude_m - lag(altitude_m) over w as change
    from p
    window w as (partition by icao24, first_air_time order by position_time)
),
cycles as (
    select icao24, first_air_time,
        count(*) filter (where change >= {CYCLE_M} and prev_drop <= -{CYCLE_M}) as cycles
    from (
        select *, min(change) over (
            partition by icao24, first_air_time order by position_time
            rows between unbounded preceding and 1 preceding
        ) as prev_drop
        from alt
    )
    group by all
),
per_flight as (
    select
        icao24, first_air_time,
        count(*) as points,
        any_value(olat) as olat, any_value(olon) as olon,
        any_value(dlat) as dlat, any_value(dlon) as dlon,
        sum(case when plat is not null then {_D("plat", "plon", "latitude", "longitude")} end)
            as between_m,
        arg_min(latitude, position_time) as first_lat,
        arg_min(longitude, position_time) as first_lon,
        arg_max(latitude, position_time) as last_lat,
        arg_max(longitude, position_time) as last_lon,
        max(
            {_D("olat", "olon", "latitude", "longitude")}
            + {_D("latitude", "longitude", "dlat", "dlon")}
        ) as max_via_m,
        sum(abs(((track_deg - ptrack + 540) % 360) - 180)) as turned_deg,
        max(case when altitude_m < {LOW_M} and cruise_so_far >= 6000
            then {_D("latitude", "longitude", "dlat", "dlon")} end) as low_far_m,
        max(altitude_m) as max_altitude_m,
        avg(speed_ms) as mean_speed_ms,
        stddev_samp(speed_ms) / nullif(avg(speed_ms), 0) as speed_spread
    from p
    group by all
)
select
    f.icao24, f.first_air_time, f.callsign, f.origin, f.dest,
    epoch(f.landing_time - f.start_time) / 60 as duration_min,
    {_D("f.olat", "f.olon", "f.dlat", "f.dlon")} / 1000 as route_km,
    ({_D("f.olat", "f.olon", "q.first_lat", "q.first_lon")} + coalesce(q.between_m, 0)
        + {_D("q.last_lat", "q.last_lon", "f.dlat", "f.dlon")})
        / nullif({_D("f.olat", "f.olon", "f.dlat", "f.dlon")}, 0) as path_ratio,
    greatest(q.max_via_m - {_D("f.olat", "f.olon", "f.dlat", "f.dlon")}, 0) / 1000
        as max_detour_km,
    coalesce(q.turned_deg, 0) / (epoch(f.landing_time - f.start_time) / 3600)
        as turn_deg_per_hour,
    coalesce(c.cycles, 0) as climb_descent_cycles,
    coalesce(q.low_far_m, 0) / 1000 as low_far_km,
    q.max_altitude_m, q.mean_speed_ms, coalesce(q.speed_spread, 0) as speed_spread
from f
join per_flight as q using (icao24, first_air_time)
left join cycles as c using (icao24, first_air_time)
where q.points >= {MIN_POINTS} and f.origin <> f.dest
    -- impossible for an airliner: a position glitch, not an unusual flight
    and q.max_altitude_m <= {MAX_ALTITUDE_M} and q.mean_speed_ms <= {MAX_SPEED_MS}
    and q.max_altitude_m >= {MIN_CRUISE_M}
order by f.first_air_time, f.icao24
"""


def track_features(flights: pa.Table, points: pa.Table, airports: pa.Table) -> pa.Table:
    """One row per finished flight with FEATURES (plus icao24, first_air_time, callsign,
    origin, dest to identify it). `flights`: silver/tracked_flights rows; `points`: their
    silver/track_points."""
    con = connect()
    con.register("flights", flights)
    con.register("points", points)
    con.register("airports", airports)
    return con.sql(_FEATURES).to_arrow_table()
