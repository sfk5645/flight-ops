"""Everything the status page (/status in api.py) shows, from what is already in the lake:

- freshness: the watchdog's checks (monitoring/freshness.py), right now;
- accuracy: the in-flight model's live scores per graded day (gold/inflight_live_scores, made
  by the daily job), for the champion and, in shadow mode, the challenger;
- alarms: unusual-flight alarms per day and kind (info records counted apart);
- shadow: the challenger's version and its shadow check result (MLflow tags), if one exists;
- drift: the newest daily input drift check (monitoring/drift.py, gold/inflight_drift).

Computed on request (a few seconds) rather than stored: nothing here is new data.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from flightops.live import feedback
from flightops.live.grading import scores_key
from flightops.models.anomaly.rules import ALARM_SEVERITIES
from flightops.monitoring import drift, freshness
from flightops.storage import LakeStorage

ACCURACY_DAYS = 14
ALARM_DAYS = 7


def accuracy(lake: LakeStorage, now: datetime, days: int = ACCURACY_DAYS) -> list[dict[str, Any]]:
    """One row per graded day and role: overall P50 error, share within 5 minutes, share of
    landings inside P10-P90, the same coverage for flights 4+ hours out (the weak spot), and
    the share of moments whose destination guess was wrong."""
    keys = [scores_key((now - timedelta(days=n)).date()) for n in range(1, days + 1)]
    keys = [k for k in keys if lake.exists(k)]
    if not keys:
        return []
    scores = lake.read_parquet_many(keys).to_pandas()
    rows = []
    for (day, role), part in scores.groupby(["date", "role"]):
        overall = part[part["slice"] == "all"].iloc[0]
        far = part[(part["slice"] == "minutes_to_landing") & (part["value"] == "240+")]
        wrong = part[(part["slice"] == "dest_guess") & (part["value"] == "wrong")]
        rows.append(
            {
                "date": str(pd.Timestamp(day).date()),
                "role": role,
                "version": str(overall["model_version"]),
                "moments": int(overall["moments"]),
                "mae": round(float(overall["mae"]), 2),
                "within_5": round(float(overall["within_5"]), 3),
                "coverage": round(float(overall["coverage"]), 3),
                "coverage_240_plus": round(float(far["coverage"].iloc[0]), 3) if len(far) else None,
                "dest_guess_wrong": round(
                    int(wrong["moments"].iloc[0]) / int(overall["moments"]), 3
                )
                if len(wrong)
                else None,
            }
        )
    return sorted(rows, key=lambda r: (r["date"], r["role"]), reverse=True)


def alarms(lake: LakeStorage, days: int = ALARM_DAYS) -> dict[str, Any]:
    """{"days": [...newest first], "kinds": {kind: [count per day]}, "info": [count per day]}."""
    events = feedback.recent_events(lake, days)
    if events.empty:
        return {"days": [], "kinds": {}, "info": []}
    events = events.drop_duplicates("event_id")
    events["day"] = pd.to_datetime(events["first_seen"], utc=True).dt.date.astype(str)
    day_list = sorted(events["day"].unique(), reverse=True)[:days]
    is_alarm = events["severity"].isin(ALARM_SEVERITIES)
    counts = events[is_alarm].groupby(["kind", "day"]).size()
    kinds = {
        kind: [int(counts.get((kind, d), 0)) for d in day_list]
        for kind in sorted(events.loc[is_alarm, "kind"].unique())
    }
    info = events[~is_alarm].groupby("day").size()
    return {"days": day_list, "kinds": kinds, "info": [int(info.get(d, 0)) for d in day_list]}


def shadow() -> dict[str, Any]:
    """The in-flight challenger and its shadow check result, or why it can't be read."""
    try:
        from mlflow import MlflowClient

        from flightops.models.registry import INFLIGHT

        client = MlflowClient()
        champion = client.get_model_version_by_alias(INFLIGHT, "champion")
        try:
            challenger = client.get_model_version_by_alias(INFLIGHT, "challenger")
        except Exception:
            return {"champion": champion.version, "challenger": None}
        if challenger.version == champion.version:
            return {"champion": champion.version, "challenger": None}
        return {
            "champion": champion.version,
            "challenger": challenger.version,
            "since": datetime.fromtimestamp(
                (challenger.last_updated_timestamp or 0) / 1000, UTC
            ).isoformat(),
            "result": challenger.tags.get("shadow", "not checked yet"),
            "detail": challenger.tags.get("shadow_detail", ""),
        }
    except Exception as error:  # the registry is online; the page still works without it
        return {"error": f"model registry unavailable: {type(error).__name__}"}


def latest_drift(lake: LakeStorage, now: datetime, days: int = 7) -> dict[str, Any] | None:
    """The newest day's drift rows, or None when there is none in the last `days`."""
    for n in range(1, days + 1):
        key = drift.drift_key((now - timedelta(days=n)).date())
        if lake.exists(key):
            rows = lake.read_parquet_many([key]).to_pandas()
            return {
                "date": str(rows["date"].iloc[0]),
                "live_rows": int(rows["live_rows"].iloc[0]),
                "inputs": rows[["feature", "group", "psi", "status"]].to_dict("records"),
            }
    return None


def report(lake: LakeStorage, now: datetime) -> dict[str, Any]:
    checks = freshness.evaluate(freshness.gather(lake, now))
    return {
        "made_at": now.isoformat(),
        "freshness": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in checks],
        "accuracy": accuracy(lake, now),
        "alarms": alarms(lake),
        "shadow": shadow(),
        "drift": latest_drift(lake, now),
    }
