from datetime import UTC, datetime

import pandas as pd
import pyarrow as pa
import pytest
from fastapi.testclient import TestClient

from flightops import api
from flightops.live import feedback
from flightops.live.anomalies import EVENT_SCHEMA, events_key
from flightops.storage import LakeStorage

KINDS = [("diversion", "high"), ("diversion", "high"), ("diversion", "low"), ("holding", "medium")]


def store_events(lake: LakeStorage) -> None:
    now = datetime.now(UTC)
    rows = [
        {"event_id": f"e{i}", "kind": kind, "subject": f"s{i}", "icao24": None,
         "callsign": None, "airport": "ATL", "latitude": 1.0, "longitude": 2.0,
         "altitude_m": None, "detail": "d", "severity": severity, "first_seen": now,
         "last_seen": now, "runs": 1}
        for i, (kind, severity) in enumerate(KINDS)
    ]  # fmt: skip
    lake.write_parquet(events_key(now.date()), pa.Table.from_pylist(rows, schema=EVENT_SCHEMA))


def test_precision_counts_reviewed_events_per_kind_and_severity(lake: LakeStorage) -> None:
    store_events(lake)
    feedback.save_label(lake, "e0", real=True, note=None)
    feedback.save_label(lake, "e1", real=False, note="normal reroute")
    feedback.save_label(lake, "e1", real=True, note="changed my mind")  # replaces the first
    with pytest.raises(KeyError):
        feedback.save_label(lake, "nope", real=True, note=None)
    table = feedback.precision(feedback.recent_events(lake), feedback.labels(lake))
    rows = {(r.kind, r.severity): r for r in table.itertuples()}
    assert (rows[("diversion", "high")].reviewed, rows[("diversion", "high")].real) == (2, 2)
    assert rows[("diversion", "high")].precision == 1.0
    assert rows[("holding", "medium")].reviewed == 0 and pd.isna(
        rows[("holding", "medium")].precision
    )


def test_feedback_through_the_api(lake: LakeStorage, monkeypatch: pytest.MonkeyPatch) -> None:
    store_events(lake)
    monkeypatch.setattr(api, "lake", lambda: lake)
    client = TestClient(api.app)
    assert len(client.get("/anomalies/events", params={"kind": "diversion"}).json()) == 3
    response = client.post("/anomalies/e2/feedback", json={"real": False, "note": "schedule"})
    assert response.status_code == 200 and response.json()["real"] is False
    assert client.post("/anomalies/zzz/feedback", json={"real": True}).status_code == 404
    events = {e["event_id"]: e for e in client.get("/anomalies/events").json()}
    assert events["e2"]["note"] == "schedule"
    precision = client.get("/anomalies/precision").json()
    assert {(p["kind"], p["severity"], p["reviewed"]) for p in precision} >= {
        ("diversion", "low", 1)
    }
