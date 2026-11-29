"""Check that live pre-departure inputs equal the training rows' (training/serving skew check).

    uv run --env-file .env python -m flightops.flows.check_predep_inputs --sample 50000

Takes a random sample of gold/training_set rows from the newest months and recomputes, with
the live code (features/predep.py) and from nothing but what a user would enter (airline,
flight number, airports, scheduled departure and arrival):
- the flight itself (distance, hours, weekday, month, days to the nearest holiday);
- delay history (from gold/delay_history_monthly);
- weather at both airports (from the same IEM reports training used; live reads
  aviationweather.gov's, which give the same values: see ingestion/live_weather.py).
Then counts the inputs that differ. Traffic, today's lateness and the inbound aircraft come
from BTS in training but from tracking live, so they can't match row for row; they are compared
once BTS publishes months we also tracked.
"""

import argparse

import pandas as pd
import pyarrow as pa

from flightops.duck import connect_lake, lake_glob
from flightops.features.predep import (
    FLIGHT_COLUMNS,
    HISTORY_COLUMNS,
    HISTORY_KEY,
    HOLIDAYS_KEY,
    WEATHER_COLUMNS,
    flight_inputs,
    history_inputs,
    weather_inputs,
)
from flightops.storage import LakeStorage
from flightops.tracking.daily import AIRPORTS_KEY

IDENTITY = ["carrier", "flight_number", "origin", "dest", "sched_dep_utc", "flight_date", "year",
            "month"]  # fmt: skip
COMPARED = FLIGHT_COLUMNS + HISTORY_COLUMNS + WEATHER_COLUMNS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sample", type=int, default=50_000)
    parser.add_argument("--months", type=int, default=6, help="newest months to sample from")
    args = parser.parse_args()

    con = connect_lake()
    columns = ", ".join(dict.fromkeys(IDENTITY + COMPARED))
    source = lake_glob("gold", "training_set")
    rows = con.sql(
        f"""
        with t as (
            select * from read_parquet('{source}', hive_partitioning = true)
        ),
        newest as (
            select {columns}
            from t
            where year * 12 + month > (select max(year * 12 + month) from t) - {args.months}
        )
        select * from newest using sample {args.sample} rows (reservoir, 11)
        """
    ).df()
    first = int((rows["year"] * 12 + rows["month"]).min()) - 1  # the month before, for weather
    reports = con.sql(
        f"""
        select * from read_parquet('{lake_glob("silver", "airport_weather")}',
            hive_partitioning = true)
        where year::integer * 12 + month::integer >= {first}
        """
    ).arrow()

    lake = LakeStorage.from_settings()
    history = lake.read_parquet(HISTORY_KEY)
    holidays = lake.read_parquet(HOLIDAYS_KEY)
    airports = lake.read_parquet(AIRPORTS_KEY)

    # what a user would enter, as the lookup turns it into UTC times
    flights = rows[["carrier", "flight_number", "origin", "dest", "sched_dep_utc"]].assign(
        sched_arr_utc=rows["sched_dep_utc"] + pd.to_timedelta(rows["sched_elapsed_min"], "min"),
        prediction_time=rows["sched_dep_utc"] - pd.Timedelta(minutes=60),
        month_index=rows["year"] * 12 + rows["month"] - 1,
        sched_dep_hour_local=rows["sched_dep_hour_local"],
        sched_arr_hour_local=rows["sched_arr_hour_local"],
    )
    table = pa.Table.from_pandas(flights, preserve_index=False)
    live = pd.concat(
        [
            flight_inputs(table, history, holidays, airports).to_pandas(),
            history_inputs(table, history).to_pandas(),
            weather_inputs(table, reports).to_pandas(),
        ],
        axis=1,
    )

    print(f"\n## Pre-departure inputs: live code vs training rows ({len(rows)} sampled)\n")
    print("| input | rows that differ | largest difference | null in training |")
    print("|---|---|---|---|")
    for column in COMPARED:
        a, b = live[column], rows[column]
        if column in ("carrier", "origin", "dest"):
            differ = a.astype(str) != b.astype(str)
            largest = "-"
        else:
            a = pd.to_numeric(a, errors="coerce").astype(float)
            b = pd.to_numeric(b, errors="coerce").astype(float)
            gap = (a - b).abs()
            differ = ~(gap.le(1e-6) | (a.isna() & b.isna()))
            largest = f"{gap[differ].max():.3f}" if differ.any() else "-"
        print(f"| {column} | {int(differ.sum())} | {largest} | {b.isna().mean():.1%} |")


if __name__ == "__main__":
    main()
