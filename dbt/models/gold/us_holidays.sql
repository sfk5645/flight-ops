{{ config(location=var('lake') ~ '/gold/us_holidays/data.parquet') }}

-- US federal holidays 2020-2040 (intermediate/int_us_holidays.sql, computed from their rules),
-- stored so live pre-departure lookups use exactly the dates training used for days_to_holiday.
select name, holiday_date
from {{ ref('int_us_holidays') }}
order by holiday_date
