"""Check that live delay-history inputs equal the training rows' (training/serving skew check).

    uv run --env-file .env python -m flightops.flows.check_predep_history --sample 50000

Takes a random sample of gold/training_set rows from the newest months, recomputes their 12
delay-history inputs with the live code (features/predep.py, reading
gold/delay_history_monthly) from nothing but the flight's own columns, and counts differences.
"""

import argparse

import pandas as pd
import pyarrow as pa

from flightops.duck import connect_lake, lake_glob
from flightops.features.predep import HISTORY_COLUMNS, HISTORY_KEY, history_inputs
from flightops.storage import LakeStorage

INPUTS = ["carrier", "flight_number", "origin", "dest", "sched_dep_hour_local",
          "sched_arr_hour_local", "year", "month"]  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sample", type=int, default=50_000)
    parser.add_argument("--months", type=int, default=6, help="newest months to sample from")
    args = parser.parse_args()

    con = connect_lake()
    source = lake_glob("gold", "training_set")
    rows = con.sql(
        f"""
        with t as (select * from read_parquet('{source}', hive_partitioning = true)),
        newest as (
            select {", ".join(INPUTS + HISTORY_COLUMNS)}
            from t
            where year * 12 + month > (select max(year * 12 + month) from t) - {args.months}
        )
        select * from newest using sample {args.sample} rows (reservoir, 11)
        """
    ).df()
    flights = rows[INPUTS].assign(month_index=rows["year"] * 12 + rows["month"] - 1)
    history = LakeStorage.from_settings().read_parquet(HISTORY_KEY)
    live = history_inputs(pa.Table.from_pandas(flights, preserve_index=False), history).to_pandas()

    print(f"\n## Delay history: live vs training ({len(rows)} sampled rows)\n")
    print("| input | rows that differ | largest difference | null in training |")
    print("|---|---|---|---|")
    for column in HISTORY_COLUMNS:
        a = pd.to_numeric(live[column], errors="coerce").astype(float)
        b = pd.to_numeric(rows[column], errors="coerce").astype(float)
        gap = (a - b).abs()
        differ = ~(gap.le(1e-6) | (a.isna() & b.isna()))
        largest = f"{gap[differ].max():.3f}" if differ.any() else "-"
        print(f"| {column} | {int(differ.sum())} | {largest} | {b.isna().mean():.1%} |")


if __name__ == "__main__":
    main()
