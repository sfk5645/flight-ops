from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest

from flightops.live.grading import scores_key
from flightops.monitoring import health

NOW = datetime(2026, 12, 9, 12, tzinfo=UTC)


class FakeLake:
    def __init__(self, files: dict[str, pd.DataFrame]) -> None:
        self.files = files

    def exists(self, key: str) -> bool:
        return key in self.files

    def read_parquet_many(self, keys: list[str]) -> pa.Table:
        return pa.Table.from_pandas(pd.concat([self.files[k] for k in keys]), preserve_index=False)


def scores(day: date, role: str, version: str, mae: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = [
        {"slice": "all", "value": "all", "moments": 1000, "mae": mae, "coverage": 0.8},
        {"slice": "minutes_to_landing", "value": "240+", "moments": 50, "mae": 20.0,
         "coverage": 0.6},
        {"slice": "dest_guess", "value": "wrong", "moments": 40, "mae": 35.0, "coverage": 0.6},
    ]  # fmt: skip
    return pd.DataFrame(rows).assign(date=day, role=role, model_version=version, within_5=0.6)


def test_accuracy_has_one_row_per_day_and_model() -> None:
    d8, d7 = date(2026, 12, 8), date(2026, 12, 7)
    both = pd.concat([scores(d8, "champion", "3", 6.9), scores(d8, "challenger", "4", 6.5)])
    lake = FakeLake({scores_key(d8): both, scores_key(d7): scores(d7, "champion", "3", 7.1)})
    rows = health.accuracy(lake, NOW)  # type: ignore[arg-type]
    assert [(r["date"], r["role"], r["mae"]) for r in rows] == [
        ("2026-12-08", "champion", 6.9), ("2026-12-08", "challenger", 6.5),
        ("2026-12-07", "champion", 7.1),
    ]  # fmt: skip
    assert rows[0]["coverage_240_plus"] == 0.6 and rows[0]["dest_guess_wrong"] == 0.04


def test_alarms_count_per_day_and_keep_info_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    events = pd.DataFrame({
        "event_id": ["a", "b", "b", "c", "d"],
        "kind": ["diversion", "diversion", "diversion", "emergency", "diversion"],
        "severity": ["high", "high", "high", "info", "high"],
        "first_seen": pd.to_datetime(["2026-12-08 10:00", "2026-12-08 11:00", "2026-12-08 11:00",
                                      "2026-12-08 12:00", "2026-12-07 09:00"], utc=True),
    })  # fmt: skip
    monkeypatch.setattr(health.feedback, "recent_events", lambda lake, days: events)
    out = health.alarms(None)  # type: ignore[arg-type]
    assert out == {"days": ["2026-12-08", "2026-12-07"], "kinds": {"diversion": [2, 1]},
                   "info": [1, 0]}  # fmt: skip
