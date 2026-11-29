{{ config(location=var('lake') ~ '/gold/route_air_time_monthly/data.parquet') }}

-- BTS air time (wheels off to wheels on) per route and month: how many flights reported one and
-- their total. The in-flight model's "usual air time" for a moment in month M is the mean over
-- the 3 months published by then (M - bts_lag_months - 2 .. M - bts_lag_months).
--
-- Its own small table (~150k rows) so that training (inflight_training_set) and live scoring
-- (flightops.features.inflight) read the same numbers: live can't afford to scan 24 months of
-- BTS every 5 minutes. Every destination in it is a "BTS airport", the only destinations the
-- in-flight model predicts for.
select
    origin,
    dest,
    year * 12 + month - 1 as month_index,
    count(air_time_min) as n,
    sum(air_time_min) as total
from {{ ref('fct_flights_hist') }}
where air_time_min is not null
group by all
order by origin, dest, month_index
