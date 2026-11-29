"""Live inputs for the pre-departure model, built the way gold/training_set builds them.

Built in steps (Phase 5, Nov 2026); so far:
- delay history: route, flight, airline and airport-hour delays from the BTS months published
  by prediction time, from gold/delay_history_monthly (dbt) with the formulas of
  dbt/macros/history.sql and the rounding of training_set's final select.

flows/check_predep_history.py recomputes training rows with this code and compares.
"""

import pyarrow as pa

from flightops.duck import connect
from flightops.features.inflight import BTS_LAG_MONTHS
from flightops.storage import lake_key

HISTORY_KEY = lake_key("gold", "delay_history_monthly")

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
    con.register("input", flights)
    con.execute("create temp table flights as select row_number() over () as row_id, * from input")
    con.register("history", history)
    return con.sql(_HISTORY).to_arrow_table().drop_columns(["row_id"])
