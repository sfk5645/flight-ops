{{
    config(
        location=var('inflight_training_set_location') or var('lake') ~ '/gold/inflight_training_set',
        options={'partition_by': 'date', 'overwrite_or_ignore': true},
    )
}}

-- In-flight model training rows: one per track point (a moment during a flight, every 15
-- minutes) of a flight with a known landing, heading for a BTS airport. Label:
-- minutes_to_landing. `date` is the UTC day the flight took off (all of a flight's moments
-- share it, so a time split never puts one flight on both sides).
--
-- Every input must be known at the moment itself, live, from tracking:
--   the plane now         position, altitude, speed, climb rate, heading (the track point)
--   the flight so far     origin and takeoff time (known once it is airborne)
--   destination           NOT where it actually landed (known only afterwards) but where the
--                         same callsign from the same origin usually went over the previous 7
--                         days of the same feed, counting flights that landed before this one
--                         took off. Measured Nov 2026 on adsb.lol: US airline flights have a
--                         guess 89.5% of the time and it is right 98%. dest_guess_right is kept
--                         for analysis only, never as an input.
--   usual air time        mean BTS air time (wheels off to on) for the route over the 3 BTS
--                         months published by then (bts_lag_months, as in training_set)
--   destination traffic   landings at the destination (any traffic, same feed) in the hour
--                         ending at the last 15-minute mark at least 20 minutes before the
--                         moment (live, an unseen landing is only declared after a 20-minute
--                         gap); normal = mean of the same hour over the previous 7 days of the
--                         feed; and planes airborne towards it (by expected destination) in the
--                         last whole 15 minutes before the moment
--   destination weather   the latest report at the expected destination observed at least 10
--                         minutes before the moment, and the one 3 hours before that (same
--                         rules as training_set's weather_now; values left out when the report
--                         is over 3 hours old). Reports from the archive (stg_airport_weather)
--                         and, for days it doesn't cover yet, the live feed
--                         (stg_airport_weather_live): the two agree report for report (Nov 29).
-- tests/inflight_training_set_is_point_in_time.sql recomputes a sample from scratch.
--
-- Live scoring computes the same inputs in flightops/features/inflight.py (same rules, written
-- again in Python's SQL); flows/check_inflight_parity.py compares the two on real data. Change
-- one, change the other.
with flights as (
    select * from {{ ref('stg_tracked_flights') }}
    where callsign is not null and origin is not null
),

-- Landed flights: the history guesses are made from.
landed as (
    select feed, callsign, origin, dest, first_air_time, landing_time
    from flights
    where dest_how in ('seen', 'inferred') and landing_time is not null
),

targets as (
    select *
    from flights
    where dest_how in ('seen', 'inferred') and landing_time is not null
),

dest_guess as (
    select
        feed,
        icao24,
        first_air_time,
        arg_max(dest, struct_pack(n := n, last := last)) as expected_dest,
        max(n) as expected_dest_flights
    from (
        select
            t.feed, t.icao24, t.first_air_time, h.dest,
            count(*) as n,
            max(h.first_air_time) as last
        from targets as t
        join landed as h
            on h.feed = t.feed
            and h.callsign = t.callsign
            and h.origin = t.origin
            and h.landing_time < t.first_air_time
            and h.first_air_time >= t.first_air_time - interval 7 day
        group by all
    )
    group by all
),

air_time_monthly as (
    select * from {{ ref('route_air_time_monthly') }}
),

bts_airports as (
    select distinct dest as iata from air_time_monthly
),

-- Destination traffic on a 15-minute grid per feed and BTS airport (empty slots count 0).
feed_span as (
    select
        feed,
        time_bucket(interval 15 minute, min(first_air_time)) as first_bucket,
        time_bucket(interval 15 minute, max(landing_time)) as last_bucket
    from {{ ref('stg_tracked_flights') }}
    group by feed
),

grid as (
    select f.feed, a.iata as airport, unnest(generate_series(
        f.first_bucket, f.last_bucket, interval 15 minute
    )) as bucket
    from feed_span as f
    cross join bts_airports as a
),

landings as (
    select feed, dest as airport, time_bucket(interval 15 minute, landing_time) as bucket,
        count(*) as n
    from {{ ref('stg_tracked_flights') }}
    where dest_how in ('seen', 'inferred') and landing_time is not null
    group by all
),

-- +1 when a plane expected at the airport takes off, -1 when it lands: the running total is
-- the number airborne towards it during each slot
inbound_changes as (
    select t.feed, g.expected_dest as airport,
        time_bucket(interval 15 minute, t.first_air_time) as bucket, count(*) as change
    from targets as t
    join dest_guess as g using (feed, icao24, first_air_time)
    group by all
    union all
    select t.feed, g.expected_dest,
        time_bucket(interval 15 minute, t.landing_time), -count(*)
    from targets as t
    join dest_guess as g using (feed, icao24, first_air_time)
    group by all
),

traffic_counts as (
    select
        g.feed,
        g.airport,
        g.bucket,
        sum(coalesce(l.n, 0)) over (
            partition by g.feed, g.airport order by g.bucket rows between 3 preceding and current row
        ) as landings_1h,
        sum(coalesce(c.change, 0)) over (
            partition by g.feed, g.airport order by g.bucket
        ) as inbound_airborne
    from grid as g
    left join landings as l using (feed, airport, bucket)
    left join (
        select feed, airport, bucket, sum(change) as change from inbound_changes group by all
    ) as c using (feed, airport, bucket)
),

traffic as (
    select
        *,
        avg(landings_1h) over (
            partition by feed, airport, epoch(bucket)::bigint % 86400
            order by bucket rows between 7 preceding and 1 preceding
        ) as landings_1h_normal
    from traffic_counts
),

-- Archive first; the live feed only for reports the archive doesn't have.
weather as (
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
    from (
        select *, 0 as source from {{ ref('stg_airport_weather') }}
        union all by name
        select *, 1 as source from {{ ref('stg_airport_weather_live') }}
    )
    qualify row_number() over (partition by airport, observed_utc order by source) = 1
),

points as (
    select
        p.*,
        f.callsign,
        f.carrier,
        f.origin,
        f.origin_how,
        f.dest as actual_dest,
        f.takeoff_time,
        f.landing_time,
        g.expected_dest as dest,
        g.expected_dest_flights,
        a.latitude as dest_lat,
        a.longitude as dest_lon,
        a.tz as dest_tz,
        year(p.position_time) * 12 + month(p.position_time) - 1 as month_index
    from {{ ref('stg_track_points') }} as p
    join targets as f using (feed, icao24, first_air_time)
    join dest_guess as g using (feed, icao24, first_air_time)
    join bts_airports as b on b.iata = g.expected_dest
    join {{ ref('stg_airports') }} as a on a.iata = g.expected_dest
),

usual_air_time as (
    select t.origin, t.dest, t.month_index, sum(s.total) / sum(s.n) as air_min, sum(s.n) as n
    from (select distinct origin, dest, month_index from points) as t
    join air_time_monthly as s
        on s.origin = t.origin and s.dest = t.dest
        and s.month_index between t.month_index - {{ var('bts_lag_months') }} - 2
            and t.month_index - {{ var('bts_lag_months') }}
    group by all
),

features as (
    select
        p.feed,
        p.icao24,
        p.first_air_time,
        p.position_time,
        p.first_air_time::date as date,
        epoch(p.landing_time - p.position_time) / 60 as minutes_to_landing,
        p.callsign,
        p.carrier,
        p.origin,
        p.dest,
        p.actual_dest,
        p.dest = p.actual_dest as dest_guess_right,
        p.expected_dest_flights,
        p.altitude_m,
        p.speed_ms,
        p.vertical_rate_ms,
        -- great-circle distance and initial bearing from the plane to the destination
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
        -- takeoff time is estimated from the first sightings; a plane first seen at cruise
        -- has none, so time flown counts from the first sighting (takeoff_seen says which)
        p.takeoff_time is not null as takeoff_known,
        epoch(p.position_time - coalesce(p.takeoff_time, p.first_air_time)) / 60
            as minutes_flown,
        u.air_min as route_air_min,
        u.n as route_flights_3m,
        hour(timezone(p.dest_tz, p.position_time)) as dest_hour_local,
        dayofweek(timezone(p.dest_tz, p.position_time)) as dest_weekday_local,
        r.landings_1h as dest_landings_1h,
        round(r.landings_1h_normal, 2)::float as dest_landings_1h_normal,
        (r.landings_1h / nullif(r.landings_1h_normal, 0))::float as dest_landings_1h_ratio,
        a.inbound_airborne as dest_inbound_airborne,
        date_diff('minute', w.observed_utc, p.position_time) as dest_wx_age_min,
        w.observed_utc > p.position_time - interval 10 minute - interval 3 hour as wx_fresh,
        w.category as wx_category,
        case when w0.observed_utc
            > p.position_time - interval 10 minute - interval 3 hour - interval 3 hour
            then w0.category end as wx_category_3h_ago,
        w.thunderstorm as wx_thunderstorm,
        w.snow_or_ice as wx_snow_or_ice,
        w.wind_kt as wx_wind_kt,
        w.gust_kt as wx_gust_kt
    from points as p
    left join usual_air_time as u using (origin, dest, month_index)
    -- the hour of landings ends at the last 15-minute mark at least 20 minutes back: the slot
    -- starting 35+ minutes before the moment is the hour's last
    left join traffic as r
        on r.feed = p.feed and r.airport = p.dest
        and r.bucket = time_bucket(interval 15 minute, p.position_time - interval 35 minute)
    left join traffic as a
        on a.feed = p.feed and a.airport = p.dest
        and a.bucket = time_bucket(interval 15 minute, p.position_time) - interval 15 minute
    asof left join weather as w
        on w.airport = p.dest and w.observed_utc <= p.position_time - interval 10 minute
    asof left join weather as w0
        on w0.airport = p.dest
        and w0.observed_utc <= p.position_time - interval 10 minute - interval 3 hour
)

select
    * exclude (
        dest_bearing_deg, track_deg, wx_fresh, wx_category, wx_category_3h_ago,
        wx_thunderstorm, wx_snow_or_ice, wx_wind_kt, wx_gust_kt
    ),
    case when wx_fresh then wx_category end as dest_flight_category,
    case when wx_fresh then wx_category - wx_category_3h_ago end as dest_category_change_3h,
    case when wx_fresh then wx_thunderstorm end as dest_thunderstorm,
    case when wx_fresh then wx_snow_or_ice end as dest_snow_or_ice,
    case when wx_fresh then wx_wind_kt end as dest_wind_kt,
    case when wx_fresh then wx_gust_kt end as dest_gust_kt,
    -- 0 = flying straight at the destination, 180 = flying away from it
    abs(((track_deg - dest_bearing_deg + 540) % 360) - 180)::float as heading_off_deg,
    (route_air_min - minutes_flown)::float as route_remaining_min,
    -- simplest physics guess: distance left / current ground speed
    (dest_distance_km / nullif(speed_ms * 0.06, 0))::float as direct_estimate_min
from features
order by date, feed, icao24, first_air_time, position_time
