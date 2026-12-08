"""The owner's verdicts on unusual-flight flags: was it really unusual?

One small file per reviewed event, feedback/anomaly_labels/<event_id>.parquet, kept forever
(the only data that is): the verdict (real or not), an optional note, when, and a copy of the
event as it was shown (kind, severity, detail), so precision can be measured even after the
event itself expires (silver/anomaly_events keeps 90 days). Marking an event again replaces
the earlier verdict.
"""

from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pyarrow as pa

from flightops.live.anomalies import events_key
from flightops.models.anomaly.rules import ALARM_SEVERITIES
from flightops.storage import LakeStorage, lake_key

PREFIX = "feedback/anomaly_labels/"
LOOKBACK_DAYS = 14  # how far back an event can be found to label it
_TIME = pa.timestamp("us", tz="UTC")
LABEL_SCHEMA = pa.schema(
    [("event_id", pa.string()), ("real", pa.bool_()), ("note", pa.string()),
     ("labeled_at", _TIME), ("kind", pa.string()), ("severity", pa.string()),
     ("detail", pa.string()), ("first_seen", _TIME)]
)  # fmt: skip


def label_key(event_id: str) -> str:
    return f"{PREFIX}{event_id}.parquet"


def daily_events_key(day: date) -> str:
    """The daily job's flags (flows/track_anomalies.py), same shape as the 5-minute events."""
    return lake_key("silver", "track_anomalies", date=day.isoformat())


def recent_events(lake: LakeStorage, days: int = LOOKBACK_DAYS) -> pd.DataFrame:
    """Events from the 5-minute rules and the daily job, the newest `days` days."""
    today = datetime.now(UTC).date()
    recent = [today - timedelta(days=n) for n in range(days)]
    keys = [events_key(d) for d in recent] + [daily_events_key(d) for d in recent]
    keys = [k for k in keys if lake.exists(k)]
    if not keys:
        return pd.DataFrame()
    events: pd.DataFrame = lake.read_parquet_many(keys).to_pandas()
    return events


def labels(lake: LakeStorage) -> pd.DataFrame:
    keys = lake.list_keys(PREFIX)
    return lake.read_parquet_many(keys).to_pandas() if keys else pd.DataFrame()


def save_label(lake: LakeStorage, event_id: str, real: bool, note: str | None) -> dict[str, object]:
    events = recent_events(lake)
    match = events[events["event_id"] == event_id] if len(events) else events
    if match.empty:
        raise KeyError(event_id)
    event = match.iloc[0]
    row = {
        "event_id": event_id,
        "real": real,
        "note": note,
        "labeled_at": datetime.now(UTC),
        "kind": event["kind"],
        "severity": event["severity"],
        "detail": event["detail"],
        "first_seen": event["first_seen"],
    }
    table = pa.Table.from_pylist([row], schema=LABEL_SCHEMA)
    lake.write_parquet(label_key(event_id), table, overwrite=True)
    return row


def precision(events: pd.DataFrame, verdicts: pd.DataFrame) -> pd.DataFrame:
    """Per kind and severity: alarms raised (info records left out), how many reviewed, and
    the share judged real."""
    events = events[events["severity"].isin(ALARM_SEVERITIES)]
    raised = events.groupby(["kind", "severity"]).size().rename("events")
    if verdicts.empty:
        reviewed = pd.DataFrame(columns=["reviewed", "real"])
    else:
        reviewed = verdicts.groupby(["kind", "severity"]).agg(
            reviewed=("real", "size"), real=("real", "sum")
        )
    table = pd.concat([raised, reviewed], axis=1).fillna(0).astype(int).reset_index()
    table["precision"] = (table["real"] / table["reviewed"].where(table["reviewed"] > 0)).round(3)
    return table


def days_covered(events: pd.DataFrame) -> tuple[date, date] | None:
    if events.empty:
        return None
    seen = pd.to_datetime(events["first_seen"], utc=True).dt.date
    return seen.min(), seen.max()
