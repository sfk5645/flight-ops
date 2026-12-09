"""Has the live world drifted from what the in-flight model learned? Population Stability Index
(PSI) per input, daily (flows/drift_check.py).

Reference: OpenSky rows of gold/inflight_training_set (the feed live predictions use), as a
profile: for a number, the share of rows in each of its deciles (bin edges from the reference)
plus the share missing; for a category (airport, airline), the share of each of the most common
values, "other" and missing. Rebuilt only when the training set gains a newer day.

Current: the live inputs predict_live saves once an hour (silver/inflight_inputs), one day.

PSI = sum over bins of (current - reference) * ln(current / reference): 0 when the shares match.
Rule of thumb: under 0.1 stable, 0.1-0.2 worth watching, over 0.2 drifted. Live inputs are the
planes in the air at each hour and training rows every 15 minutes of finished flights, so even
with nothing changed the two differ a little: a jump from the usual level matters more than the
level itself.
"""

import json
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from flightops.duck import connect_lake, lake_glob
from flightops.models.delay.inflight import CATEGORICAL, FEATURE_GROUPS
from flightops.storage import LakeStorage, lake_key

PROFILE_KEY = "silver/drift_reference/profile.json"
REFERENCE_ROWS = 300_000
TOP_CATEGORIES = 40
EPSILON = 1e-4  # a bin empty on one side would make the log infinite
STABLE, DRIFTED = 0.1, 0.2
# Calendar inputs aren't compared: one day's sample has a single weekday, so they always
# "drift". Weather inputs are compared but reported as their own group: they swing with the
# day's weather (Dec 9 test: wind, gusts, cloud 0.35-0.5), which is the world, not a fault.
SKIPPED = {"dest_hour_local", "dest_weekday_local"}
FEATURES = [c for group in FEATURE_GROUPS.values() for c in group if c not in SKIPPED]
GROUP_OF = {c: group for group, columns in FEATURE_GROUPS.items() for c in columns}


def inputs_prefix(day: date) -> str:
    return f"silver/inflight_inputs/date={day.isoformat()}/"


def drift_key(day: date) -> str:
    return lake_key("gold", "inflight_drift", date=day.isoformat())


def status(psi: float) -> str:
    return "stable" if psi < STABLE else "watch" if psi < DRIFTED else "drifted"


def profile(reference: pd.DataFrame) -> dict[str, Any]:
    """Bins and shares per input, from reference rows."""
    out: dict[str, Any] = {}
    for column in FEATURES:
        values = reference[column]
        if column in CATEGORICAL:
            text = values.astype("string")
            shares = text.value_counts(normalize=True, dropna=True)
            top = shares.head(TOP_CATEGORIES)
            out[column] = {"kind": "category", "values": list(top.index),
                           "shares": shares_of_categories(text, list(top.index))}  # fmt: skip
        else:
            numbers = pd.to_numeric(values, errors="coerce").astype(float)
            edges = np.unique(np.nanquantile(numbers.dropna(), np.linspace(0.1, 0.9, 9)))
            out[column] = {"kind": "number", "edges": edges.tolist(),
                           "shares": shares_of_numbers(numbers, edges)}  # fmt: skip
    return out


def shares_of_numbers(values: pd.Series, edges: np.ndarray) -> list[float]:
    """Share in each bin between edges (len(edges) + 1 bins), then the share missing."""
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    present = numbers[~np.isnan(numbers)]
    counts = np.bincount(np.searchsorted(edges, present, side="right"), minlength=len(edges) + 1)
    return [*(counts / max(len(numbers), 1)).tolist(), float(np.isnan(numbers).mean())]


def shares_of_categories(values: pd.Series, top: list[str]) -> list[float]:
    """Share of each top value, then everything else, then missing."""
    text = values.astype("string")
    n = max(len(text), 1)
    each = [float((text == v).sum()) / n for v in top]
    missing = float(text.isna().sum()) / n
    return [*each, max(0.0, 1 - sum(each) - missing), missing]


def psi(reference: list[float], current: list[float]) -> float:
    r = np.clip(np.asarray(reference, dtype=float), EPSILON, None)
    c = np.clip(np.asarray(current, dtype=float), EPSILON, None)
    return float(np.sum((c - r) * np.log(c / r)))


def compare(ref: dict[str, Any], current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column, spec in ref.items():
        if column not in current:
            continue
        if spec["kind"] == "category":
            shares = shares_of_categories(current[column], spec["values"])
        else:
            shares = shares_of_numbers(current[column], np.asarray(spec["edges"]))
        score = psi(spec["shares"], shares)
        rows.append({"feature": column, "group": GROUP_OF.get(column, ""),
                     "psi": round(score, 4), "status": status(score),
                     "missing_reference": round(spec["shares"][-1], 4),
                     "missing_live": round(shares[-1], 4)})  # fmt: skip
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)


@dataclass(frozen=True)
class Reference:
    newest_day: str
    profile: dict[str, Any]


def newest_training_day(lake: LakeStorage) -> str:
    days = {k.split("date=")[1][:10] for k in lake.list_keys("gold/inflight_training_set/")}
    return max(days)


def reference(lake: LakeStorage) -> Reference:
    """The cached profile, rebuilt when the training set has a newer day than it was made from."""
    newest = newest_training_day(lake)
    if lake.exists(PROFILE_KEY):
        cached = json.loads(lake.read_bytes(PROFILE_KEY))
        if cached["newest_day"] == newest and set(cached["profile"]) == set(FEATURES):
            return Reference(newest, cached["profile"])
    columns = ", ".join(FEATURES)
    rows = (
        connect_lake()
        .sql(
            f"""
            select {columns}
            from read_parquet('{lake_glob("gold", "inflight_training_set")}',
                hive_partitioning = true)
            where feed = 'opensky'
            using sample {REFERENCE_ROWS} rows (reservoir, 7)
            """
        )
        .df()
    )
    made = Reference(newest, profile(rows))
    lake.write_bytes(
        PROFILE_KEY, json.dumps({"newest_day": newest, "profile": made.profile}).encode()
    )
    return made
