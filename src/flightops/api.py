"""Local API: delay predictions for one flight.

    uv run --env-file .env uvicorn flightops.api:app --port 8000

Then open http://localhost:8000/docs to try it, or:

    curl "localhost:8000/predep?carrier=DL&flight_number=1184&origin=ATL&dest=LGA\
&departure=2026-11-30T15:00&arrival=2026-11-30T17:10"

Endpoints:
- /predep    before departure: minutes late at arrival (P10 / P50 / P90) for a flight and its
             scheduled times (local, from the booking), with the main reasons
- /inflight  in the air: the newest landing-time prediction for a callsign (predict_live runs
             every 5 minutes), and with the scheduled arrival, minutes late
- /health    which model versions are loaded

Runs on the owner's laptop only (no public hosting: $0 budget). Reads R2 like the pipelines.
"""

from datetime import UTC, datetime, timedelta
from functools import cache
from typing import Annotated, Any
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Query

from flightops.duck import connect
from flightops.features.predep import HISTORY_KEY
from flightops.flows.predict_live import DATASET as PREDICTIONS
from flightops.live.lookup import BadQueryError, FlightQuery, PredepLookup
from flightops.storage import LakeStorage

app = FastAPI(title="Flight Ops", description="Delay predictions (runs locally)")


@cache
def lake() -> LakeStorage:
    return LakeStorage.from_settings()


@cache
def predep() -> PredepLookup:
    return PredepLookup(lake())


@app.get("/health")
def health() -> dict[str, Any]:
    return {"predep_model_version": predep().version}


@app.get("/predep")
def predict_predep(
    carrier: Annotated[str, Query(min_length=2, max_length=2, examples=["DL"])],
    flight_number: Annotated[int, Query(gt=0, examples=[1184])],
    origin: Annotated[str, Query(min_length=3, max_length=3, examples=["ATL"])],
    dest: Annotated[str, Query(min_length=3, max_length=3, examples=["LGA"])],
    departure: Annotated[datetime, Query(description="scheduled, local time at the origin")],
    arrival: Annotated[datetime, Query(description="scheduled, local time at the destination")],
) -> dict[str, Any]:
    query = FlightQuery(
        carrier=carrier.upper(),
        flight_number=flight_number,
        origin=origin.upper(),
        dest=dest.upper(),
        departure_local=departure.replace(tzinfo=None),
        arrival_local=arrival.replace(tzinfo=None),
    )
    try:
        return predep().predict(query)
    except BadQueryError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def _taxi_in(airport: str) -> float | None:
    """Usual taxi-in at the airport (BTS, newest 3 months in the table)."""
    con = connect()
    con.register("history", lake().read_parquet(HISTORY_KEY))
    row = con.execute(
        """
        select sum(total) / sum(n) from history
        where kind = 'taxi_in' and dest = ?
            and month_index > (select max(month_index) from history where kind = 'taxi_in') - 3
        """,
        [airport],
    ).fetchone()
    return None if row is None or row[0] is None else float(row[0])


@app.get("/inflight")
def predict_inflight(
    callsign: Annotated[str, Query(examples=["DAL1184"])],
    arrival: Annotated[
        datetime | None, Query(description="scheduled arrival, local time (optional)")
    ] = None,
) -> dict[str, Any]:
    now = datetime.now(UTC)
    keys: list[str] = []
    for day in (now.date(), now.date() - timedelta(days=1)):
        keys = sorted(lake().list_keys(f"silver/{PREDICTIONS}/date={day.isoformat()}/"))
        if keys:
            break
    if not keys:
        raise HTTPException(status_code=503, detail="no live predictions yet")
    table = lake().read_parquet(keys[-1]).to_pandas()
    match = table[table["callsign"].str.strip().str.upper() == callsign.strip().upper()]
    if match.empty:
        raise HTTPException(
            status_code=404,
            detail="not in the air, not tracked, or no usual destination known for it",
        )
    row = match.iloc[0]
    result: dict[str, Any] = {
        "callsign": callsign.upper(),
        "route": f"{row['origin']}-{row['dest']} (destination = its usual one)",
        "predicted_at_utc": row["predicted_at"].isoformat(),
        "position_time_utc": row["position_time"].isoformat(),
        "minutes_to_landing": {
            q: round(float(row[f"minutes_{q}"]), 1) for q in ("p10", "p50", "p90")
        },
        "landing_utc": {
            q: row[f"landing_{q}"].floor("s").isoformat() for q in ("p10", "p50", "p90")
        },
        "model_version": row["model_version"],
    }
    if arrival is not None:
        taxi = _taxi_in(row["dest"])
        tz = predep()._tz.get(row["dest"])
        if taxi is not None and tz:
            scheduled = arrival.replace(tzinfo=ZoneInfo(tz)).astimezone(UTC)
            result["minutes_late"] = {
                q: round(
                    (row[f"landing_{q}"] + timedelta(minutes=taxi) - scheduled).total_seconds()
                    / 60,
                    1,
                )
                for q in ("p10", "p50", "p90")
            }
            result["taxi_in_min"] = round(taxi, 1)
    return result
