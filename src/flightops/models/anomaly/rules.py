"""Rule-based flags for unusual flights, checked every 5 minutes (flows/predict_live.py).

Each rule finds a clear-cut situation; the Isolation Forest (Phase 6 step 2) looks for the
strange flights rules can't describe. One row per flag, with what it is about (a plane or an
airport), where, and a plain-words detail.

Severity "info" means recorded (shown on the map, counted) but not an alarm: single planes
holding and planes lost with no warning sign happen hundreds of times a day and were never
incidents when checked (Dec 2026). Alarms are every other severity (ALARM_SEVERITIES).

Rules (thresholds measured on real OpenSky data, Nov 2026):
- emergency      transponder code 7700 (emergency), 7600 (radio failure) or 7500 (unlawful
                 interference) in the 2 newest airborne snapshots of a plane whose code was
                 otherwise steady over the last hour. On Nov 28-29 these codes appeared on ~300
                 planes a day, almost all garbled signals cycling through random codes
                 (3371, 7123, 7334, ...); in 2 consecutive snapshots ~40; with a steady code
                 ~20 (12 of them 7700). 7500 (unlawful interference) is not flagged: it passed
                 these tests 30 times Nov 30-Dec 3, every one surely a transponder error;
                 live/anomalies.py only logs how many planes show it. Recorded as info: in
                 the Dec 8 review none of 4 emergency planes did anything unusual afterwards
                 (all carried on to their usual destination). When one does turn back or land
                 elsewhere the return/diversion alarm fires and says it squawked first.
- holding        (info) an airline flight in the air for the last HOLD_WINDOW, fast (average speed
                 >= HOLD_MIN_SPEED_MS) but never more than HOLD_RADIUS_M from where it has been
                 on average: circling, usually in a holding pattern near its destination.
                 Snapshots are 5 minutes apart, too sparse to follow a racetrack's turns, so the
                 test is "going fast but not getting anywhere". Callsigns that mostly fly loops
                 (landing where they took off, in the destination history) are skipped: flight
                 schools, survey and patrol flights circle by design (90 of 884 holds Nov 30-
                 Dec 3; 316 were airliners that landed nearby within 90 minutes). Only real
                 airlines (the callsign prefix maps to an IATA carrier): 37% of holds were
                 military, school and survey callsigns. Named after the nearest large airport
                 within NEAR_AIRPORT_M, else the nearest medium one (Singapore's holding areas
                 are nearer the Tengah air base than Changi). But when the callsign's usual
                 destination (most frequent in the landed history from the same origin) is
                 within HOLD_DEST_MAX_M, named after that: Dec 13 review, planes queueing for
                 Newark circled between Philadelphia and Newark and were named PHL.
- airport_holding  AIRPORT_HOLD_MIN or more airline planes holding near the same airport at
                 once: weather, a closed runway, congestion. One plane holding is routine
                 (~140 a day); 3+ at one airport happened ~7 times a day Nov 30-Dec 7.
                 Airports within AIRPORT_HOLD_MERGE_M of each other count as one alarm, named
                 after the one with most planes (Dec 8: one storm at Kuala Lumpur made three
                 alarms, at KUL, Subang and Malacca). Recorded as info at airports where it
                 happens most days (on HOLD_ROUTINE_DAYS or more of the previous 7, any
                 severity): Dec 10 review, Busan's evening arrivals turn 400-600 degrees every
                 day (circling approach), so 3 planes "holding" there is normal.
- diversion      an airline flight that landed in the last DIVERSION_WINDOW somewhere other
                 than where the same callsign from the same origin usually goes (>= 3 times in
                 7 days, the in-flight model's expected destination); landing back at its own
                 origin is a return. Both ends must have been seen, the flight 20+ minutes and
                 above 1,500 m: with guessed origins and landings, or ground blips, most flags
                 were false (Nov 29: 70 at once, mostly 0-5 minute "returns"). Only landings
                 within DIVERSION_NEAR_M of the usual destination: weather and closures send
                 flights to a nearby airport, while a landing far away was the airline flying
                 the number on a new route 60 times out of 116 (Nov 30-Dec 3: the same callsign
                 flew it again later). Dec 8 review, 6 of 10 false: three "returns" were
                 planes that never left the gate but sent one garbled airborne report
                 (14,000-23,000 m), one landing came 4 minutes after a report at cruise
                 height, one was San Diego named as a small field 13 km away. So: at least
                 DIVERSION_MIN_POSITIONS airborne reports, a possible final descent (at most
                 LANDING_MAX_DESCENT_MS from the last airborne report) and more than
                 DIVERSION_SAME_AIRPORT_M from the usual destination. Dec 10 review: one more
                 gate-parked plane got through (three reports at 7,600-12,800 m, all at 0
                 m/s), so the last airborne report must also be moving at LANDING_MIN_SPEED_MS
                 or more (a real final approach is ~70 m/s). Dec 13 review: "never went there"
                 looks back 7 days plus DIVERSION_WEEKLY_SLACK, since a weekly pattern (a
                 Saturday-only routing) took off 11 minutes later than the week before and
                 just missed a 7-day window.
- signal_lost    a plane last seen at cruise height (>= CRUISE_M), not near an airport, 60-90
                 minutes ago, in a 1-degree square where cruising planes pass often and
                 rarely vanish (coverage_cells, previous days). OpenSky's receivers lose planes
                 at cruise height constantly (Nov 29: 227 in 70 minutes with "busy square" as the
                 only test), so a loss only stands out where losses are rare. Even there 96% of
                 losses flagged at 20 minutes came back (Nov 30-Dec 3: the daily job joined the
                 gap); every plane that stayed gone had been missing 75+ minutes. An alarm
                 (high) only with a warning sign before the loss: an emergency code (7700/7600
                 in 2+ snapshots in the hour before) or descending faster than LOST_DESCENT_MS.
                 Otherwise info: of 1,207 losses Dec 4-7 none had either sign.
- airport_slowdown  takeoffs at a BTS airport in the 3 whole hours before now under
                 SLOWDOWN_RATIO of normal (same local weekday and hour, tracked days), when
                 normal is at least SLOWDOWN_MIN_NORMAL. Skipped when the whole network is
                 down too (that means our data stopped, not the airports). Dec 10 review, 0 of
                 10 real: late evenings (small counts that swing with the weekday schedule,
                 and a "normal" from Thanksgiving-season weeks) and a 3-day OpenSky coverage
                 gap at Honolulu (0 takeoffs, and 0 landings too). So only windows ending
                 SLOWDOWN_FIRST_HOUR-SLOWDOWN_LAST_HOUR local, and only while landings are still
                 seen (at least SLOWDOWN_MIN_LANDINGS_RATIO of their normal): an airport we
                 can't see at all is a coverage gap. Dec 27 review: on Christmas Day five
                 airports "slowed" to 40-60% of a normal Friday, all day, in clear weather (the
                 network ran at 82%): a thin holiday schedule, planned. On THIN_SCHEDULE_HOLIDAYS
                 (local date at the airport) a slowdown is recorded as info.
"""

from datetime import date, datetime, timedelta

import pyarrow as pa

from flightops.duck import connect
from flightops.features.inflight import DEST_HISTORY_DAYS
from flightops.tracking.geo import distance_m
from flightops.tracking.segments import clean_positions

EMERGENCY = {"7700": "emergency", "7600": "radio failure"}
HIJACK = "7500"  # logged, not flagged (see above)
STEADY_MAX_CODES = 2  # other codes a plane may show in the hour (a code change by ATC is normal)

HOLD_WINDOW = timedelta(minutes=30)
HOLD_RADIUS_M = 25_000
HOLD_MIN_SPEED_MS = 80
HOLD_MIN_ALTITUDE_M = 600
HOLD_MIN_POSITIONS = 5
HOLD_LOOP_SHARE = 0.5  # skip callsigns whose landed flights mostly ended where they started
AIRPORT_HOLD_MIN = 3
AIRPORT_HOLD_HIGH = 6
AIRPORT_HOLD_MERGE_M = 100_000  # holding groups this close are one event (one storm, one queue)
HOLD_ROUTINE_DAYS = 3  # of the previous 7 with an airport_holding event: normal there
NEAR_AIRPORT_M = 80_000
HOLD_DEST_MAX_M = 200_000  # usual destination this close: the hold is for it

DIVERSION_WINDOW = timedelta(hours=3)
DIVERSION_MIN_USUAL = 3
DIVERSION_MIN_FLIGHT_MIN = 20
DIVERSION_MIN_ALTITUDE_M = 1500
# weather and airport closures send flights to an airport near their destination; landing far
# away is more often the airline flying that number on a new route, so it isn't flagged
DIVERSION_NEAR_M = 500_000
# a "different" airport this close to the usual one is the same landing given the wrong name
# (an approach position reported on the ground beside a small airfield)
DIVERSION_SAME_AIRPORT_M = 15_000
DIVERSION_WEEKLY_SLACK_H = 6  # weekly flights leave at slightly different times
DIVERSION_MIN_POSITIONS = 3  # airborne reports; ghost flights have one garbled one
LANDING_MAX_DESCENT_MS = 25  # faster from the last airborne report to the ground is a glitch
LANDING_MIN_SPEED_MS = 30  # slower last airborne report: a parked plane's garbled report

CRUISE_M = 6000
# a leg ends after a 20-minute gap (segments.GAP_S), but most planes come back within 45 minutes
LOST_AFTER = timedelta(minutes=60)
LOST_UNTIL = timedelta(minutes=90)
LOST_FAR_FROM_AIRPORT_M = 100_000
LOST_DESCENT_MS = -20  # ~4,000 ft/min; normal descents from cruise are 5-15 m/s
LOST_SIGNS_BEFORE = timedelta(hours=1)
SQUAWK_LOOKBACK = LOST_UNTIL + LOST_SIGNS_BEFORE  # how much squawk history detect() needs
# "normally tracked": planes cruise through the 1-degree square often (track points a day) and
# rarely vanish there (legs that vanished at cruise height a day, previous days)
COVERED_MIN_POINTS = 50
COVERED_MAX_VANISHED = 0.5

SLOWDOWN_RATIO = 0.4
SLOWDOWN_MIN_NORMAL = 15
NETWORK_MIN_RATIO = 0.7
SLOWDOWN_FIRST_HOUR = 8  # local hour the 3-hour window ends (05:00-08:00 is the first one)
THIN_SCHEDULE_HOLIDAYS = ("Thanksgiving", "Christmas Day", "New Year's Day", "Independence Day")
SLOWDOWN_LAST_HOUR = 21  # (18:00-21:00 the last)
SLOWDOWN_MIN_LANDINGS_RATIO = 0.4

ALARM_SEVERITIES = ("high", "medium", "low")

FLAG_COLUMNS = ["kind", "subject", "icao24", "callsign", "airport", "latitude", "longitude",
                "altitude_m", "detail", "severity"]  # fmt: skip


def _emergency() -> str:
    codes = ", ".join(f"'{c}'" for c in EMERGENCY)
    names = " ".join(f"when '{c}' then '{n}'" for c, n in EMERGENCY.items())
    return f"""
    with snaps as (
        select distinct snapshot_time from squawks order by snapshot_time desc limit 2
    ),
    newest as (
        select icao24, any_value(callsign) as callsign, any_value(squawk) as squawk,
            count(*) as n, arg_max(latitude, snapshot_time) as latitude,
            arg_max(longitude, snapshot_time) as longitude,
            arg_max(coalesce(baro_altitude, geo_altitude), snapshot_time) as altitude_m
        from squawks
        where snapshot_time in (select snapshot_time from snaps)
            and squawk in ({codes}) and not coalesce(on_ground, false)
        group by icao24
        having count(*) = 2 and count(distinct squawk) = 1
    ),
    steady as (
        select icao24, count(distinct squawk) filter (where squawk not in ({codes})) as others
        from squawks
        where snapshot_time >= epoch($recent_start)
        group by icao24
    )
    select
        'emergency' as kind, n.icao24 as subject, n.icao24, trim(n.callsign) as callsign,
        null as airport, n.latitude, n.longitude, n.altitude_m,
        'squawk ' || n.squawk || ' (' || case n.squawk {names} end || ')' as detail,
        'info' as severity
    from newest as n
    join steady as s using (icao24)
    where s.others <= {STEADY_MAX_CODES}
    """


_HOLDING = f"""
with recent as (
    select s.icao24, s.t, s.latitude, s.longitude, s.altitude_m, s.speed_ms
    from smoothed as s
    where s.airborne and s.t >= $since
),
centre as (
    select icao24, avg(latitude) as clat, avg(longitude) as clon, count(*) as n,
        avg(speed_ms) as speed, min(altitude_m) as low, max(t) as last_t
    from recent
    group by icao24
),
spread as (
    select r.icao24,
        max({distance_m("r.latitude", "r.longitude", "c.clat", "c.clon")}) as radius,
        arg_max(r.latitude, r.t) as latitude, arg_max(r.longitude, r.t) as longitude,
        arg_max(r.altitude_m, r.t) as altitude_m
    from recent as r
    join centre as c using (icao24)
    group by r.icao24
),
held as (
    select c.*, s.radius, s.latitude, s.longitude, s.altitude_m
    from centre as c
    join spread as s using (icao24)
    where c.n >= {HOLD_MIN_POSITIONS} and c.speed >= {HOLD_MIN_SPEED_MS}
        and c.low >= {HOLD_MIN_ALTITUDE_M} and s.radius <= {HOLD_RADIUS_M}
),
nearest as (
    select icao24, arg_min(iata, (type <> 'large_airport', m)) as airport,
        arg_min(m, (type <> 'large_airport', m)) as airport_m
    from (
        select h.icao24, a.iata, a.type,
            {distance_m("h.clat", "h.clon", "a.latitude", "a.longitude")} as m
        from held as h
        join airports as a
            on a.iata is not null and a.type in ('large_airport', 'medium_airport')
            and abs(a.latitude - h.clat) < 1 and abs(a.longitude - h.clon) < 1.5
    )
    where m <= {NEAR_AIRPORT_M}
    group by icao24
),
bound as (
    select f.icao24, hi.dest, count(*) as n, max(hi.first_air_time) as last
    from held as h
    join flights as f on f.icao24 = h.icao24 and f.end_reason = 'still_flying'
    join history as hi on hi.callsign = f.callsign and hi.origin = f.origin
    where hi.dest is not null and hi.dest <> f.origin
    group by all
),
bound_for as (
    select b.icao24, a.iata as airport,
        {distance_m("h.clat", "h.clon", "a.latitude", "a.longitude")} as airport_m
    from (select icao24, arg_max(dest, (n, last)) as dest from bound group by icao24) as b
    join held as h using (icao24)
    join airports as a on a.iata = b.dest
),
named as (
    select h.icao24,
        case when d.airport_m <= {HOLD_DEST_MAX_M} then d.airport else n.airport end as airport,
        case when d.airport_m <= {HOLD_DEST_MAX_M} then d.airport_m else n.airport_m end
            as airport_m
    from held as h
    left join bound_for as d using (icao24)
    left join nearest as n using (icao24)
)
select
    'holding' as kind, h.icao24 as subject, h.icao24, f.callsign, n.airport,
    h.latitude, h.longitude, h.altitude_m,
    'circling for 30+ min within ' || round(h.radius / 1000)::int || ' km' ||
        coalesce(', ' || round(n.airport_m / 1000)::int || ' km from ' || n.airport, '')
        as detail,
    'info' as severity
from held as h
join flights as f
    on f.icao24 = h.icao24 and f.end_reason = 'still_flying' and f.carrier is not null
left join named as n on n.icao24 = h.icao24
where f.callsign not in (
    select callsign from history
    where callsign is not null
    group by callsign
    having avg((origin = dest)::int) >= {HOLD_LOOP_SHARE}
)
"""

_AIRPORT_HOLDING = f"""
with per_airport as (
    select h.airport, count(*) as n, list(h.callsign) as callsigns,
        any_value(a.latitude) as latitude, any_value(a.longitude) as longitude,
        any_value(a.type) as type
    from holds as h
    join airports as a on a.iata = h.airport
    where h.airport is not null
    group by h.airport
),
-- each airport joins the busiest holding airport within reach (itself if it is the busiest)
lead as (
    select p.airport,
        arg_max(q.airport, (q.n, q.type = 'large_airport', q.airport)) as lead
    from per_airport as p
    join per_airport as q
        on {distance_m("p.latitude", "p.longitude", "q.latitude", "q.longitude")}
            <= {AIRPORT_HOLD_MERGE_M}
    group by p.airport
),
-- and that one's leader in turn, so a chain (Malacca -> Subang -> KUL) ends in one place
lead2 as (
    select a.airport, b.lead from lead as a join lead as b on b.airport = a.lead
)
select
    'airport_holding' as kind, l.lead as subject, null as icao24, null as callsign,
    l.lead as airport, any_value(c.latitude) as latitude, any_value(c.longitude) as longitude,
    null::double as altitude_m,
    sum(p.n) || ' airline planes holding near ' || l.lead
        || coalesce(' (and nearby ' || string_agg(p.airport, ', ' order by p.airport)
            filter (where p.airport <> l.lead) || ')', '')
        || ' (' || array_to_string(list_sort(flatten(list(p.callsigns))), ', ') || ')'
        || case when l.lead in (select airport from routine_holding)
            then ', as most days here' else '' end
        as detail,
    case
        when l.lead in (select airport from routine_holding) then 'info'
        when sum(p.n) >= {AIRPORT_HOLD_HIGH} then 'high'
        else 'medium'
    end as severity
from per_airport as p
join lead2 as l using (airport)
join per_airport as c on c.airport = l.lead
group by l.lead
having sum(p.n) >= {AIRPORT_HOLD_MIN}
"""

_DIVERSION = f"""
with landed_now as (
    -- both ends actually seen (an origin taken from the previous leg, or a landing guessed from
    -- where the plane vanished, made most false flags), a real flight (not a ground blip)
    select * from flights
    where dest_how = 'seen' and origin_how = 'seen' and landing_time >= $since
        and airline_icao is not null and callsign is not null
        and landing_time - takeoff_time >= interval {DIVERSION_MIN_FLIGHT_MIN} minute
        and max_altitude_m >= {DIVERSION_MIN_ALTITUDE_M}
        and positions >= {DIVERSION_MIN_POSITIONS}
        and coalesce(last_speed_ms, 0) >= {LANDING_MIN_SPEED_MS}
),
squawked as (
    select icao24, min(squawk) as squawk
    from squawks
    where squawk in ({", ".join(f"'{c}'" for c in EMERGENCY)}) and not coalesce(on_ground, false)
    group by icao24
    having count(*) >= 2
),
usual as (
    select l.icao24, l.first_air_time, h.dest, count(*) as n, max(h.first_air_time) as last
    from landed_now as l
    join history as h
        on h.callsign = l.callsign and h.origin = l.origin
        and h.landing_time < l.first_air_time
        and h.first_air_time >= l.first_air_time - interval {DEST_HISTORY_DAYS} day
    group by all
),
expected as (
    select icao24, first_air_time,
        arg_max(dest, struct_pack(n := n, last := last)) as usual_dest, max(n) as times,
        arg_max(last, struct_pack(n := n, last := last)) as usual_last,
        list(dest) as all_dests
    from usual
    group by all
),
went_before as (
    select distinct l.icao24, l.first_air_time
    from landed_now as l
    join history as h
        on h.callsign = l.callsign and h.origin = l.origin and h.dest = l.dest
        and h.landing_time < l.first_air_time
        and h.first_air_time >= l.first_air_time
            - interval {DEST_HISTORY_DAYS * 24 + DIVERSION_WEEKLY_SLACK_H} hour
)
select
    case when l.dest = l.origin then 'return' else 'diversion' end as kind,
    l.icao24 || '@' || strftime(l.first_air_time, '%Y%m%d%H%M') as subject,
    l.icao24, l.callsign, l.dest as airport,
    l.last_latitude as latitude, l.last_longitude as longitude, null::double as altitude_m,
    case when l.dest = l.origin
        then 'returned to ' || l.origin || ' (usually flies to ' || e.usual_dest || ')'
        else 'landed at ' || l.dest || ', usually flies ' || l.origin || '-' || e.usual_dest
            || ' (' || e.times || ' times in 7 days)'
    end || coalesce(', after squawking ' || q.squawk, '') as detail,
    'high' as severity
from landed_now as l
join expected as e using (icao24, first_air_time)
left join airports as a on a.iata = l.dest
left join airports as u on u.iata = e.usual_dest
left join squawked as q on q.icao24 = l.icao24
where e.times >= {DIVERSION_MIN_USUAL} and l.dest <> e.usual_dest
    and e.usual_dest <> l.origin  -- callsigns that usually come back (tours, training)
    -- somewhere it never went in the 7 days, and the usual pattern still current (flown in
    -- the last 2 days): a schedule change (Southwest, Nov 29) isn't a diversion
    and not list_contains(e.all_dests, l.dest)
    -- (returns excepted: turning back a week apart is two returns, not a timetable)
    and (l.dest = l.origin
        or (l.icao24, l.first_air_time) not in (select (icao24, first_air_time) from went_before))
    and e.usual_last >= l.first_air_time - interval 2 day
    and (l.dest = l.origin or {
    distance_m("a.latitude", "a.longitude", "u.latitude", "u.longitude")
} between {DIVERSION_SAME_AIRPORT_M} and {DIVERSION_NEAR_M})
    -- a real landing: from the last airborne report down to the airport in the time available
    and coalesce(l.last_altitude_m, 0) - coalesce(a.elevation_ft * 0.3048, 0)
        <= {LANDING_MAX_DESCENT_MS} * greatest(
            epoch(coalesce(l.first_ground_time, l.landing_time) - l.last_air_time), 60)
"""

_SIGNAL_LOST = f"""
with lost as (
    select * from flights
    where end_reason = 'vanished' and last_altitude_m >= {CRUISE_M}
        and last_air_time between $lost_until and $lost_after
),
signs as (  -- an emergency code in 2+ snapshots in the hour before it vanished
    select l.icao24, l.first_air_time, any_value(s.squawk) as squawk
    from lost as l
    join squawks as s
        on s.icao24 = l.icao24 and s.squawk in ('7700', '7600')
        and to_timestamp(s.snapshot_time) between l.last_air_time - interval {
    int(LOST_SIGNS_BEFORE.total_seconds())
} second and l.last_air_time
    group by all
    having count(*) >= 2
),
near as (
    select l.icao24, l.first_air_time,
        min({distance_m("l.last_latitude", "l.last_longitude", "a.latitude", "a.longitude")})
            as airport_m
    from lost as l
    join airports as a
        on a.iata is not null and a.type in ('large_airport', 'medium_airport')
        and abs(a.latitude - l.last_latitude) < 1.5 and abs(a.longitude - l.last_longitude) < 2
    group by all
)
select
    'signal_lost' as kind,
    l.icao24 || '@' || strftime(l.first_air_time, '%Y%m%d%H%M') as subject,
    l.icao24, l.callsign, null as airport, l.last_latitude as latitude,
    l.last_longitude as longitude, l.last_altitude_m as altitude_m,
    'last seen at ' || round(l.last_altitude_m)::int || ' m, '
        || date_diff('minute', l.last_air_time, $now) || ' min ago, where cruising planes are'
        || ' normally tracked' || case
            when g.squawk is not null then ', after squawking ' || g.squawk
            when l.last_vertical_rate_ms <= {LOST_DESCENT_MS} then ', descending at '
                || round(-l.last_vertical_rate_ms)::int || ' m/s'
            else ': no warning sign, most likely a coverage gap' end as detail,
    case when g.squawk is not null or l.last_vertical_rate_ms <= {LOST_DESCENT_MS}
        then 'high' else 'info' end as severity
from lost as l
left join near as n using (icao24, first_air_time)
left join signs as g using (icao24, first_air_time)
join coverage as c
    on c.lat_cell = floor(l.last_latitude) and c.lon_cell = floor(l.last_longitude)
where coalesce(n.airport_m, 1e9) > {LOST_FAR_FROM_AIRPORT_M}
    and c.points_per_day >= {COVERED_MIN_POINTS}
    and c.vanished_per_day <= {COVERED_MAX_VANISHED}
"""

_SLOWDOWN = f"""
with moves as (
    select origin as airport, count(*) as deps
    from flights
    where carrier in (select carrier from bts_carriers) and origin is not null
        and coalesce(takeoff_time, first_air_time) >= $window_start
        and coalesce(takeoff_time, first_air_time) < $window_end
    group by origin
),
landings as (
    select dest as airport, count(*) as arrs
    from flights
    where carrier in (select carrier from bts_carriers) and dest is not null
        and dest_how in ('seen', 'inferred')
        and landing_time >= $window_start and landing_time < $window_end
    group by dest
),
now_vs_normal as (
    select a.iata as airport, a.latitude, a.longitude,
        coalesce(m.deps, 0) as deps, n.deps_3h_normal as normal,
        coalesce(l.arrs, 0) as arrs, n.arrs_3h_normal as arrs_normal,
        n.hour_local, timezone(a.tz, $window_end)::date in (select day from holidays) as holiday
    from normal as n
    join airports as a on a.iata = n.airport
    left join moves as m on m.airport = n.airport
    left join landings as l on l.airport = n.airport
    where n.weekday_local = isodow(timezone(a.tz, $window_end))
        and n.hour_local = hour(timezone(a.tz, $window_end))
),
network as (
    select sum(deps) / nullif(sum(normal), 0) as ratio from now_vs_normal
)
select
    'airport_slowdown' as kind, airport || '@' || strftime($window_end, '%Y%m%d%H') as subject,
    null as icao24, null as callsign, airport, latitude, longitude, null::double as altitude_m,
    deps || ' takeoffs in the last 3 hours, normally ' || round(normal)::int
        || case when holiday then ', on a holiday (thin schedule)' else '' end as detail,
    case when holiday then 'info' when deps <= normal * 0.2 then 'high' else 'medium' end
        as severity
from now_vs_normal
where normal >= {SLOWDOWN_MIN_NORMAL} and deps < normal * {SLOWDOWN_RATIO}
    and (select ratio from network) >= {NETWORK_MIN_RATIO}
    and hour_local between {SLOWDOWN_FIRST_HOUR} and {SLOWDOWN_LAST_HOUR}
    -- landings still seen: otherwise we can't see the airport (a coverage gap)
    and arrs >= arrs_normal * {SLOWDOWN_MIN_LANDINGS_RATIO}
"""


def detect(
    *,
    now: datetime,
    positions: pa.Table,
    flights: pa.Table,
    squawks: pa.Table,
    history: pa.Table,
    normal: pa.Table,
    coverage: pa.Table,
    airports: pa.Table,
    bts_carriers: list[str],
    routine_holding: list[str] | None = None,
    holidays: list[date] | None = None,
) -> pa.Table:
    """Every rule's flags at `now` (the newest snapshot time), as one table (FLAG_COLUMNS).

    positions: the run's snapshot window; flights: track_flights(positions); squawks: the
    SQUAWK_LOOKBACK of raw snapshots before now (snapshot_time, icao24, callsign, squawk, on_ground,
    latitude, longitude, baro_altitude, geo_altitude); history: landed flights of the previous
    days (features.inflight.cached_history); normal: features.predep traffic normal; coverage:
    coverage_cells(); airports: silver/airports; routine_holding: airports with an
    airport_holding event on HOLD_ROUTINE_DAYS or more of the previous 7 days; holidays: dates
    of THIN_SCHEDULE_HOLIDAYS."""
    con = connect()
    recent = positions.filter(
        pa.compute.greater_equal(
            positions.column("snapshot_time"), int((now - HOLD_WINDOW).timestamp()) - 600
        )
    )
    clean_positions(con, recent)
    con.register("flights", flights)
    con.register("squawks", squawks)
    con.register("history", history)
    con.register("normal", normal)
    con.register("coverage", coverage)
    con.register("airports", airports)
    con.register("bts_carriers", pa.table({"carrier": bts_carriers}))
    routine = pa.array(routine_holding or [], pa.string())
    con.register("routine_holding", pa.table({"airport": routine}))
    con.register("holidays", pa.table({"day": pa.array(holidays or [], pa.date32())}))
    end = now.replace(minute=0, second=0, microsecond=0)
    holds = con.sql(_HOLDING, params={"since": now - HOLD_WINDOW}).to_arrow_table()
    con.register("holds", holds)
    queries: list[tuple[str, dict[str, object]]] = [
        (_emergency(), {"recent_start": now - timedelta(minutes=55)}),
        ("select * from holds", {}),
        (_AIRPORT_HOLDING, {}),
        (_DIVERSION, {"since": now - DIVERSION_WINDOW}),
        (
            _SIGNAL_LOST,
            {"lost_after": now - LOST_AFTER, "lost_until": now - LOST_UNTIL, "now": now},
        ),  # fmt: skip
        (_SLOWDOWN, {"window_start": end - timedelta(hours=3), "window_end": end}),
    ]
    columns = ", ".join(FLAG_COLUMNS)
    tables = [
        con.sql(f"select {columns} from ({sql})", params=params or None)
        .to_arrow_table()
        .cast(_SCHEMA)
        for sql, params in queries
    ]
    return pa.concat_tables(tables)


_SCHEMA = pa.schema(
    [
        ("kind", pa.string()),
        ("subject", pa.string()),
        ("icao24", pa.string()),
        ("callsign", pa.string()),
        ("airport", pa.string()),
        ("latitude", pa.float64()),
        ("longitude", pa.float64()),
        ("altitude_m", pa.float64()),
        ("detail", pa.string()),
        ("severity", pa.string()),
    ]
)


_COVERAGE = f"""
with points as (
    select floor(latitude)::integer as lat_cell, floor(longitude)::integer as lon_cell,
        count(*) / $days as points_per_day
    from track_points
    where altitude_m >= {CRUISE_M}
    group by all
),
vanished as (
    select floor(last_latitude)::integer as lat_cell, floor(last_longitude)::integer as lon_cell,
        count(*) / $days as vanished_per_day
    from legs
    where end_reason = 'vanished' and last_altitude_m >= {CRUISE_M}
    group by all
)
select p.lat_cell, p.lon_cell, p.points_per_day, coalesce(v.vanished_per_day, 0)
    as vanished_per_day
from points as p
left join vanished as v using (lat_cell, lon_cell)
"""


def coverage_cells(track_points: pa.Table, legs: pa.Table, days: int) -> pa.Table:
    """Per 1-degree square: cruise-height track points a day (how many planes pass) and legs
    lost at cruise height a day, from `days` days of silver/track_points and tracked_flights."""
    con = connect()
    con.register("track_points", track_points)
    con.register("legs", legs)
    return con.sql(_COVERAGE, params={"days": days}).to_arrow_table()
