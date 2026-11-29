"""Grade a day of live in-flight predictions against the landings tracking detected.

predict_live writes one file per 5-minute run (silver/inflight_predictions, kept 3 days). Once
the daily job has built a day's tracked flights, every prediction made that day can be scored:
the answer is the flight's detected landing, exactly the label the model was trained on
(minutes from the position to wheels-on, for landings seen or inferred).

A prediction made on day D is for a flight that took off on D, or on D-1 for planes flying
over midnight; the daily job for D runs on the evening of D+1, when both days' tracked
flights exist.

Outputs:
- silver/inflight_predictions_daily/date=D: the day's predictions in one file with the answer
  attached (kept 30 days, for shadow mode and looking into bad days);
- gold/inflight_live_scores/date=D: the scores, overall and by minutes to landing and by
  whether the destination guess was right (kept 90 days; the monitoring dashboard reads it).

The same plane is often predicted from the same position by more than one run (its position
hadn't been updated yet); only the first prediction from each position counts.
"""

from datetime import date, timedelta

import pandas as pd
import pyarrow as pa

from flightops.duck import connect
from flightops.features.inflight import LANDED
from flightops.models.delay.inflight import band
from flightops.models.delay.metrics import score
from flightops.storage import LakeStorage, lake_key
from flightops.tracking.daily import tracked_flights_key

RUNS = "inflight_predictions"
DAILY = "inflight_predictions_daily"
SCORES = "inflight_live_scores"

# What the daily file keeps (position details and landing times can be rebuilt from these).
KEPT = ["predicted_at", "icao24", "first_air_time", "position_time", "carrier", "origin", "dest",
        "minutes_p10", "minutes_p50", "minutes_p90", "model_version"]  # fmt: skip


def daily_key(day: date) -> str:
    return lake_key("silver", DAILY, date=day.isoformat())


def scores_key(day: date) -> str:
    return lake_key("gold", SCORES, date=day.isoformat())


_GRADED = f"""
with first_from_position as (
    select {", ".join(KEPT)}
    from predictions
    qualify row_number() over (
        partition by icao24, first_air_time, position_time order by predicted_at
    ) = 1
)
select
    p.*,
    f.dest as actual_dest,
    f.landing_time,
    case when f.dest_how in {LANDED} and f.landing_time is not null
        then epoch(f.landing_time - p.position_time) / 60
    end as minutes_to_landing,
    case
        when f.icao24 is null then 'flight_not_tracked'
        when f.dest_how not in {LANDED} or f.landing_time is null then 'landing_unknown'
        else 'graded'
    end as outcome
from first_from_position as p
left join flights as f using (icao24, first_air_time)
order by p.predicted_at, p.icao24
"""


def attach_landings(predictions: pa.Table, flights: pa.Table) -> pa.Table:
    """One row per (flight, position) with its detected landing and minutes_to_landing."""
    con = connect()
    con.register("predictions", predictions)
    con.register("flights", flights)
    return con.sql(_GRADED).to_arrow_table()


def score_rows(graded: pd.DataFrame, day: date) -> pd.DataFrame:
    """Scores overall, by minutes to landing and by destination guess (right / wrong)."""
    rows = graded[graded["outcome"] == "graded"].copy()
    rows["band"] = band(rows["minutes_to_landing"].to_numpy()).to_numpy()
    rows["guess"] = (rows["dest"] == rows["actual_dest"]).map({True: "right", False: "wrong"})
    slices = [("all", "all", rows)]
    slices += [("minutes_to_landing", str(k), g) for k, g in rows.groupby("band", observed=True)]
    slices += [("dest_guess", str(k), g) for k, g in rows.groupby("guess")]

    out = []
    for kind, value, part in slices:
        if part.empty:
            continue
        scores = score(
            part["minutes_to_landing"].to_numpy(float),
            *(part[f"minutes_{q}"].to_numpy(float) for q in ("p10", "p50", "p90")),
        )
        out.append({"date": day, "slice": kind, "value": value, "moments": len(part), **scores})
    table = pd.DataFrame(out)
    table["model_version"] = ",".join(sorted(rows["model_version"].unique()))
    return table


def grade_day(lake: LakeStorage, day: date) -> tuple[pd.DataFrame, pd.Series]:
    """Grade `day`'s predictions; returns (scores, how many moments had each outcome)."""
    runs = lake.list_keys(f"silver/{RUNS}/date={day.isoformat()}/")
    if not runs:
        raise FileNotFoundError(f"no live predictions on {day}")
    predictions = lake.read_parquet_many(runs, columns=KEPT)
    flight_keys = [tracked_flights_key(d) for d in (day - timedelta(days=1), day)]
    flights = lake.read_parquet_many(
        [k for k in flight_keys if lake.exists(k)],
        columns=["icao24", "first_air_time", "dest", "dest_how", "landing_time"],
    )
    graded = attach_landings(predictions, flights)
    lake.write_parquet(daily_key(day), graded, overwrite=True)

    frame = graded.to_pandas()
    scores = score_rows(frame, day)
    lake.write_parquet(scores_key(day), pa.Table.from_pandas(scores), overwrite=True)
    return scores, frame["outcome"].value_counts()
