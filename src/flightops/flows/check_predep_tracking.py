"""Training/serving skew check for the pre-departure model's tracking inputs.

    uv run --env-file .env python -m flightops.flows.check_predep_tracking \\
        --start 2026-10-29 --end 2026-10-31

Traffic (6 inputs), today's lateness (6) and the inbound aircraft (3) come from BTS in
training (gold/training_set) but from our own tracking live (features/predep.py
tracking_inputs), so they can't match row for row. This check takes the training rows of days
that were also tracked (the adsb.lol backfill, silver/adsblol_tracked_flights, covers Oct 22-Nov
20 2026), rebuilds their 15 tracking inputs with the live code, and reports:

1. per input: how often each is missing, how closely live follows training (correlation,
   typical gap), and how the inbound plane's status compares;
2. what the skew costs: the champion's error on the same flights with the training inputs vs
   with the live ones (every other input unchanged), against the real arrival delay.

The days need 7 tracked days before them (lateness and the inbound guess look back a week).
The live normal (traffic_normal) is built from NORMAL_DAYS tracked days; here they start at the
backfill's first day, so they include days after the checked ones. Prints counts only, never
aircraft identifiers.
"""

import argparse
import logging
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pyarrow as pa

from flightops.duck import connect_lake, lake_glob
from flightops.features.predep import (
    HISTORY_KEY,
    LEG_COLUMNS,
    NORMAL_DAYS,
    TRACKING_COLUMNS,
    bts_carriers,
    tracking_inputs,
    traffic_normal,
)
from flightops.live.champion import load_champion
from flightops.models.delay.features import CATEGORICAL, FEATURES
from flightops.models.registry import PREDEP, signature_example
from flightops.storage import LakeStorage, lake_key
from flightops.tracking.daily import AIRPORTS_KEY

log = logging.getLogger(__name__)

BACKFILL = "adsblol_tracked_flights"
LOOKBACK_DAYS = 8  # lateness and the inbound guess use the 7 days before, plus the previous leg
COUNTS = {"origin_deps_3h", "dest_arrs_3h", "inbound_days_same"}


def backfill_legs(lake: LakeStorage, first: date, last: date) -> pa.Table:
    days = [first + timedelta(days=n) for n in range((last - first).days + 1)]
    keys = [lake_key("silver", BACKFILL, date=d.isoformat()) for d in days]
    legs = lake.read_parquet_many([k for k in keys if lake.exists(k)], columns=LEG_COLUMNS)
    return legs.filter(pa.compute.is_valid(legs.column("carrier")))


def compare(train: pd.Series, live: pd.Series) -> dict[str, object]:
    a = pd.to_numeric(train, errors="coerce").astype(float)
    b = pd.to_numeric(live, errors="coerce").astype(float)
    both = a.notna() & b.notna()
    gap = (a - b)[both].abs()
    return {
        "missing (training / live)": f"{a.isna().mean():.1%} / {b.isna().mean():.1%}",
        "correlation": f"{np.corrcoef(a[both], b[both])[0, 1]:.2f}" if both.sum() > 2 else "-",
        "same": f"{(gap < 0.5).mean():.0%}" if train.name in COUNTS else "-",
        "median gap": f"{gap.median():.2f}" if len(gap) else "-",
        "mean (training / live)": f"{a[both].mean():.2f} / {b[both].mean():.2f}",
    }


def scores(model: object, rows: pd.DataFrame) -> dict[str, float]:
    minutes = model.predict(signature_example(rows[FEATURES], CATEGORICAL))  # type: ignore[attr-defined]
    truth = rows["arr_delay_min"].to_numpy()
    p10, p50, p90 = (minutes[q].to_numpy() for q in ("p10", "p50", "p90"))
    return {
        "P50 error (MAE, min)": float(np.abs(p50 - truth).mean()),
        "within 15 min": float((np.abs(p50 - truth) <= 15).mean()),
        "range catches it": float(((truth >= p10) & (truth <= p90)).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    con = connect_lake()
    months = sorted({(d.year, d.month) for d in (args.start, args.end)})
    where = " or ".join(f"(year = {y} and month = {m})" for y, m in months)
    rows = con.sql(
        f"""
        select * from read_parquet('{lake_glob("gold", "training_set")}', hive_partitioning = true)
        where ({where}) and flight_date between $start and $end
        """,
        params={"start": args.start, "end": args.end},
    ).df()
    log.info("%d training rows %s..%s", len(rows), args.start, args.end)

    lake = LakeStorage.from_settings()
    history = lake.read_parquet(HISTORY_KEY)
    airports = lake.read_parquet(AIRPORTS_KEY)
    carriers = bts_carriers(history)
    legs = backfill_legs(
        lake, args.start - timedelta(days=LOOKBACK_DAYS), args.end + timedelta(days=1)
    )
    first_tracked = min(
        date.fromisoformat(k.split("date=")[1][:10]) for k in lake.list_keys(f"silver/{BACKFILL}/")
    )
    normal_days = backfill_legs(
        lake, first_tracked, first_tracked + timedelta(days=NORMAL_DAYS - 1)
    )
    normal = traffic_normal(
        normal_days,
        airports,
        carriers,
        first_tracked,
        first_tracked + timedelta(days=NORMAL_DAYS - 1),
    )

    flights = rows[
        ["carrier", "flight_number", "origin", "dest", "sched_dep_utc", "flight_date"]
    ].assign(
        prediction_time=rows["sched_dep_utc"] - pd.Timedelta(minutes=60),
        month_index=rows["year"] * 12 + rows["month"] - 1,
        flight_date=pd.to_datetime(rows["flight_date"]).dt.date,  # a date, as the lookup sends
    )
    live = tracking_inputs(
        pa.Table.from_pandas(flights, preserve_index=False), legs, normal, history, airports
    ).to_pandas()

    print(
        f"\n## Tracking inputs: live code vs training, {args.start}..{args.end} "
        f"({len(rows):,} flights)\n"
    )
    table = pd.DataFrame({c: compare(rows[c].rename(c), live[c]) for c in TRACKING_COLUMNS
                          if c != "inbound_status"}).T  # fmt: skip
    print(table.to_markdown())

    status = pd.crosstab(
        rows["inbound_status"].fillna("none"), live["inbound_status"].fillna("none"),
        normalize="index",
    ).round(3)  # fmt: skip
    print("\n### Inbound plane at prediction time (rows: training, columns: live; share of row)\n")
    print(status.to_markdown())

    model, version = load_champion(lake, PREDEP)
    swapped = rows.copy()
    for column in TRACKING_COLUMNS:
        swapped[column] = live[column].to_numpy()
    result = pd.DataFrame({"training inputs": scores(model, rows),
                           "live tracking inputs": scores(model, swapped)}).T  # fmt: skip
    print(f"\n### What it costs: champion v{version} on the same flights\n")
    print(result.to_markdown(floatfmt=".3f"))


if __name__ == "__main__":
    main()
