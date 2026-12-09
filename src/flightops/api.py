"""Local API: delay predictions for one flight.

    uv run --env-file .env uvicorn flightops.api:app --port 8000

Then open http://localhost:8000 for the web app (flight lookup, live map, alarms, status, all
with a menu at the top), http://localhost:8000/docs for the raw API, or:

    curl "localhost:8000/predep?carrier=DL&flight_number=1184&origin=ATL&dest=LGA\
&departure=2026-11-30T15:00&arrival=2026-11-30T17:10"

Endpoints:
- /predep    before departure: minutes late at arrival (P10 / P50 / P90) for a flight and its
             scheduled times (local, from the booking), with the main reasons
- /          the web app's pages (/, /map, /alarms, /status, /review), files in web/
- /inflight  in the air: the newest landing-time prediction for a callsign, or carrier and
             flight number (predict_live runs every 5 minutes), and with the scheduled
             arrival, minutes late
- /anomalies/now        unusual flights flagged in the latest 5-minute run
- /anomalies/events     flag events of the last days, with your verdicts so far
- /anomalies/{event_id}/feedback   mark an event real (true) or not (false), with a note
- /anomalies/precision  per kind: events raised, reviewed, share judged real
- /review    a page to judge a batch of events on a map (make the batch first with
             flows/review_sample.py)
- /health    which model versions are loaded
- /map       live map: current alarms and routine records, recent alarms, every tracked plane;
             refreshes every 5 minutes (JSON at /map/data)
- /status    is everything working? data freshness, live accuracy per day, alarms per day,
             shadow mode (JSON at /status/data; cached 5 minutes)

Runs on the owner's laptop only (no public hosting: $0 budget). Reads R2 like the pipelines.
"""

import json
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Annotated, Any
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from flightops.duck import connect
from flightops.features.predep import HISTORY_KEY
from flightops.flows.predict_live import DATASET as PREDICTIONS
from flightops.flows.review_sample import BATCH
from flightops.live import feedback
from flightops.live.anomalies import NOW_KEY
from flightops.live.lookup import BadQueryError, FlightQuery, PredepLookup
from flightops.models.anomaly.rules import ALARM_SEVERITIES
from flightops.monitoring import health as health_report
from flightops.storage import LakeStorage

app = FastAPI(title="Flight Ops", description="Delay predictions (runs locally)")


@cache
def lake() -> LakeStorage:
    return LakeStorage.from_settings()


@cache
def predep() -> PredepLookup:
    return PredepLookup(lake())


WEB = Path(__file__).parent / "web"
app.mount("/web", StaticFiles(directory=WEB), name="web")


def _page(name: str) -> str:
    return (WEB / name).read_text()


@app.get("/", response_class=HTMLResponse)
def lookup_page() -> str:
    """The web app's home: look up a flight (before departure, and in the air)."""
    return _page("lookup.html")


@app.get("/alarms", response_class=HTMLResponse)
def alarms_page() -> str:
    """Recent alarms with Real/False buttons."""
    return _page("alarms.html")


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


def _newest_predictions() -> pd.DataFrame:
    """The newest predict_live run's rows (every tracked plane in the air)."""
    now = datetime.now(UTC)
    keys: list[str] = []
    for day in (now.date(), now.date() - timedelta(days=1)):
        keys = sorted(lake().list_keys(f"silver/{PREDICTIONS}/date={day.isoformat()}/"))
        if keys:
            break
    if not keys:
        raise HTTPException(status_code=503, detail="no live predictions yet")
    table: pd.DataFrame = lake().read_parquet(keys[-1]).to_pandas()
    return table


@app.get("/inflight")
def predict_inflight(
    callsign: Annotated[str | None, Query(examples=["DAL1184"])] = None,
    carrier: Annotated[str | None, Query(description="or the airline's 2-letter code")] = None,
    flight_number: Annotated[int | None, Query(description="with carrier")] = None,
    arrival: Annotated[
        datetime | None, Query(description="scheduled arrival, local time (optional)")
    ] = None,
) -> dict[str, Any]:
    if not callsign and not (carrier and flight_number):
        raise HTTPException(status_code=422, detail="give a callsign, or carrier and flight_number")
    table = _newest_predictions()
    if callsign:
        match = table[table["callsign"].str.strip().str.upper() == callsign.strip().upper()]
    else:
        # what's on the booking (DL 1184); the plane broadcasts its ICAO callsign (DAL1184)
        match = table[
            (table["carrier"] == (carrier or "").strip().upper())
            & (pd.to_numeric(table["flight_number"], errors="coerce") == flight_number)
        ]
    if match.empty:
        raise HTTPException(
            status_code=404,
            detail="not in the air, not tracked, or no usual destination known for it",
        )
    row = match.iloc[0]
    result: dict[str, Any] = {
        "callsign": str(row["callsign"]).strip(),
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


def _records(frame: Any) -> list[dict[str, Any]]:
    """JSON-friendly rows (times as ISO text, missing values as null)."""
    out = frame.astype(object).where(frame.notna(), None)
    return [
        {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}
        for row in out.to_dict("records")
    ]


@app.get("/anomalies/now")
def anomalies_now() -> list[dict[str, Any]]:
    if not lake().exists(NOW_KEY):
        return []
    return _records(lake().read_parquet(NOW_KEY).to_pandas())


@app.get("/anomalies/events")
def anomaly_events(
    days: Annotated[int, Query(ge=1, le=14)] = 2,
    kind: Annotated[str | None, Query(examples=["diversion"])] = None,
    include_info: bool = False,
) -> list[dict[str, Any]]:
    """Alarms of the last days; include_info adds the records that aren't alarms (single
    planes holding, losses with no warning sign)."""
    events = feedback.recent_events(lake(), days)
    if events.empty:
        return []
    if not include_info:
        events = events[events["severity"].isin(ALARM_SEVERITIES)]
    if kind:
        events = events[events["kind"] == kind]
    verdicts = feedback.labels(lake())
    if not verdicts.empty:
        events = events.merge(verdicts[["event_id", "real", "note"]], on="event_id", how="left")
    return _records(events.sort_values("first_seen", ascending=False))


class Verdict(BaseModel):
    real: bool
    note: str | None = None


@app.post("/anomalies/{event_id}/feedback")
def anomaly_feedback(event_id: str, verdict: Verdict) -> dict[str, Any]:
    try:
        row = feedback.save_label(lake(), event_id, verdict.real, verdict.note)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="no such event in the last 14 days") from error
    return _records(pd.DataFrame([row]))[0]


@app.get("/anomalies/precision")
def anomaly_precision() -> list[dict[str, Any]]:
    events = feedback.recent_events(lake(), 90)
    if events.empty:
        return []
    return _records(feedback.precision(events, feedback.labels(lake())))


@app.get("/review", response_class=HTMLResponse)
def review_page() -> str:
    return _page("review.html")


@app.get("/review/batch")
def review_batch() -> dict[str, Any]:
    if not BATCH.exists():
        raise HTTPException(status_code=404, detail="no batch yet: run flows/review_sample.py")
    batch: dict[str, Any] = json.loads(BATCH.read_text())
    verdicts = feedback.labels(lake())
    done = {} if verdicts.empty else dict(zip(verdicts["event_id"], verdicts["real"], strict=True))
    for event in batch["events"]:
        event["real"] = bool(done[event["event_id"]]) if event["event_id"] in done else None
    return batch


STATUS_CACHE = timedelta(minutes=5)
_status: dict[str, Any] = {}


@app.get("/status/data")
def status_data() -> dict[str, Any]:
    """monitoring/health.report, rebuilt at most every STATUS_CACHE (it takes ~15 s)."""
    now = datetime.now(UTC)
    if not _status or now - _status["at"] > STATUS_CACHE:
        _status.update(at=now, report=health_report.report(lake(), now))
    report: dict[str, Any] = _status["report"]
    return report


@app.get("/status", response_class=HTMLResponse)
def status_page() -> str:
    return _page("status.html")


RECENT_ALARMS = timedelta(hours=3)


@app.get("/map/data")
def map_data() -> dict[str, Any]:
    """Current flags (latest 5-minute run), alarms seen in the last RECENT_ALARMS, and the
    newest prediction for every tracked plane in the air."""
    now = datetime.now(UTC)
    flags = lake().read_parquet(NOW_KEY).to_pandas() if lake().exists(NOW_KEY) else pd.DataFrame()
    current = set(flags["event_id"]) if len(flags) else set()
    events = feedback.recent_events(lake(), 1)
    recent = pd.DataFrame()
    if len(events):
        events = events.drop_duplicates("event_id", keep="last")
        last = pd.to_datetime(events["last_seen"], utc=True)
        recent = events[
            events["severity"].isin(ALARM_SEVERITIES)
            & (last >= now - RECENT_ALARMS)
            & ~events["event_id"].isin(current)
            & events["latitude"].notna()
        ]
    columns = ["event_id", "kind", "severity", "callsign", "airport", "latitude", "longitude",
               "altitude_m", "detail", "first_seen"]  # fmt: skip
    planes = _newest_predictions()
    return {
        "made_at": now.isoformat(),
        "predicted_at": planes["predicted_at"].max().isoformat() if len(planes) else None,
        "now": _records(flags[columns]) if len(flags) else [],
        "recent": _records(recent.assign(last_seen=recent["last_seen"])[[*columns, "last_seen"]])
        if len(recent)
        else [],
        "planes": _plane_rows(planes),
    }


def _plane_rows(planes: pd.DataFrame) -> list[list[Any]]:
    """[lat, lon, callsign, origin, dest, altitude m, minutes to landing (P50)] per plane."""
    planes = planes[planes["latitude"].notna() & planes["longitude"].notna()]
    columns: list[pd.Series] = [
        planes["latitude"].astype(float).round(3),
        planes["longitude"].astype(float).round(3),
        planes["callsign"].astype("string").str.strip(),
        planes["origin"].astype("string"),
        planes["dest"].astype("string"),
        planes["altitude_m"].fillna(0).astype(float).round(0).astype(int),
        planes["minutes_p50"].astype(float).round(0).astype(int),
    ]
    return [list(row) for row in zip(*(c.tolist() for c in columns), strict=True)]


@app.get("/map", response_class=HTMLResponse)
def map_page() -> str:
    return _page("map.html")
