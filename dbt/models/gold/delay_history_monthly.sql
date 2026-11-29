{{ config(location=var('lake') ~ '/gold/delay_history_monthly/data.parquet') }}

-- Monthly delay totals from BTS, the raw material of the pre-departure model's "delay history"
-- inputs: per key and month, how many completed flights (n), their total delay in minutes and
-- how many were more than 15 minutes late. One row per kind, key and month:
--   route        origin, dest                          arrival delay
--   flight       carrier, flight_number, origin, dest  arrival delay
--   carrier      carrier                               arrival delay
--   origin_hour  origin, hour_local (scheduled dep)    departure delay
--   dest_hour    dest, hour_local (scheduled arr)      arrival delay
--   air_time     origin, dest                          air time (wheels off to on)
--   taxi_in      dest                                  taxi-in minutes
--   distance     origin, dest                          route distance in miles (BTS's, the
--                                                      same for every flight of a route)
-- The last two give the inbound aircraft's expected arrival at the gate (intermediate/
-- int_inbound.sql computes them the same way, from completed flights; late15 means nothing
-- for them).
--
-- training_set computes the same totals inline (macros/history.sql) and turns them into
-- averages over the 3 published months; live lookups (flightops/features/predep.py) read this
-- table and apply the same formulas, because scanning 24 months of BTS per lookup is too slow.
-- flows/check_predep_inputs.py checks that both give the same numbers.
with completed as (
    select
        carrier, flight_number, origin, dest, sched_dep_hour_local,
        hour(timezone(dest_tz, sched_arr_utc)) as sched_arr_hour_local,
        arr_delay_min, dep_delay_min, air_time_min, taxi_in_min, distance_mi,
        year * 12 + month - 1 as month_index
    from {{ ref('fct_flights_hist') }}
    where status = 'completed' and arr_delay_min is not null
)

{%- set kinds = [
    ('route', 'null::varchar', 'null::integer', 'origin', 'dest', 'null::integer', 'arr_delay_min'),
    ('flight', 'carrier', 'flight_number', 'origin', 'dest', 'null::integer', 'arr_delay_min'),
    ('carrier', 'carrier', 'null::integer', 'null::varchar', 'null::varchar', 'null::integer', 'arr_delay_min'),
    ('origin_hour', 'null::varchar', 'null::integer', 'origin', 'null::varchar', 'sched_dep_hour_local', 'dep_delay_min'),
    ('dest_hour', 'null::varchar', 'null::integer', 'null::varchar', 'dest', 'sched_arr_hour_local', 'arr_delay_min'),
    ('air_time', 'null::varchar', 'null::integer', 'origin', 'dest', 'null::integer', 'air_time_min'),
    ('taxi_in', 'null::varchar', 'null::integer', 'null::varchar', 'dest', 'null::integer', 'taxi_in_min'),
    ('distance', 'null::varchar', 'null::integer', 'origin', 'dest', 'null::integer', 'distance_mi'),
] %}
{% for kind, carrier, number, origin, dest, hour, delay in kinds %}
select
    '{{ kind }}' as kind,
    {{ carrier }} as carrier,
    {{ number }} as flight_number,
    {{ origin }} as origin,
    {{ dest }} as dest,
    {{ hour }} as hour_local,
    month_index,
    count({{ delay }}) as n,
    sum({{ delay }}) as total,
    count_if({{ delay }} > 15) as late15
from completed
group by all
{% if not loop.last %}union all{% endif %}
{% endfor %}
order by kind, carrier, flight_number, origin, dest, hour_local, month_index
