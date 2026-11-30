"""Isolation Forest: flags flights whose path shape is rare (track_features.py).

The idea: pick a feature and a random cut, again and again, until a flight is alone. Normal
flights look like thousands of others and take many cuts to isolate; a flight with an odd
shape (a long detour, circling, descending far from its destination) is isolated in a few. The
fewer cuts on average over many random trees, the more unusual. No labels are needed, which is
why it suits this job: nobody has a list of "unusual flights" to learn from.

Trained on TRAIN_DAYS days of finished airline flights and retrained when the saved model is
RETRAIN_AFTER old (the daily job checks). FLAG_SHARE sets how many flights get flagged: the
score threshold is that top share of the training days' scores, kept with the model so every
day is judged by the same bar. Which flags were really unusual is measured with the owner's
feedback, like the rules.

Saved to R2 as models/track-anomaly/<trained date>.joblib with its threshold and training
summary; `current` names the newest.
"""

import io
import json
from dataclasses import dataclass
from datetime import date

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest  # type: ignore[import-untyped]

from flightops.models.anomaly.track_features import FEATURES
from flightops.storage import LakeStorage

TRAIN_DAYS = 14
RETRAIN_AFTER_DAYS = 7
FLAG_SHARE = 0.0005  # ~20 of ~40,000 airline flights a day
TREES = 300
SEED = 7
PREFIX = "models/track-anomaly/"


# Route shape is judged against the same route's flights: Europe-Japan flights detour
# 1,500-3,000 km around closed airspace every day (Nov 2026), which is normal for them. These
# replace path_ratio, max_detour_km and duration_min in the model with "compared with the
# route's median" versions; routes with fewer than ROUTE_MIN_FLIGHTS training flights are
# compared with flights of similar distance (comparing a rare 12-hour route with all flights,
# mostly short hops, made it look 7 times too long).
ROUTE_RELATIVE = {"path_ratio": "ratio", "duration_min": "ratio", "max_detour_km": "difference"}
ROUTE_MIN_FLIGHTS = 3
# routes with too few flights are compared with flights of similar length instead
DISTANCE_BANDS_KM = [0, 300, 600, 1000, 1500, 2500, 4000, 6000, 8000, 10000, 13000, 1e9]
MODEL_FEATURES = [
    *(f"route_{f}" for f in ROUTE_RELATIVE),
    *(f for f in FEATURES if f not in ROUTE_RELATIVE),
]


@dataclass
class TrackModel:
    forest: IsolationForest
    threshold: float  # scores below it are flagged (lower = more unusual)
    trained_on: date
    flights: int
    route_medians: pd.DataFrame  # origin, dest, and the median of each ROUTE_RELATIVE feature
    band_medians: pd.DataFrame  # the same per distance band

    def prepare(self, rows: pd.DataFrame) -> pd.DataFrame:
        return with_route_features(rows, self.route_medians, self.band_medians)

    def scores(self, rows: pd.DataFrame) -> np.ndarray:
        values = self.prepare(rows)[MODEL_FEATURES].to_numpy(float)
        return np.asarray(self.forest.score_samples(values))

    def flag(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Rows with the route-relative features, `score` and `flagged`."""
        out = self.prepare(rows)
        out["score"] = self.forest.score_samples(out[MODEL_FEATURES].to_numpy(float))
        out["flagged"] = out["score"] < self.threshold
        return out


def _band(route_km: pd.Series) -> pd.Series:
    return pd.cut(route_km, DISTANCE_BANDS_KM, labels=False, right=False).astype(int)


def route_medians(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per route with >= ROUTE_MIN_FLIGHTS flights, per distance band): medians of
    ROUTE_RELATIVE features."""
    grouped = rows.groupby(["origin", "dest"])
    per_route = grouped[list(ROUTE_RELATIVE)].median()[grouped.size() >= ROUTE_MIN_FLIGHTS]
    per_band = rows.assign(band=_band(rows["route_km"])).groupby("band")[list(ROUTE_RELATIVE)]
    return per_route.reset_index(), per_band.median().reset_index()


def with_route_features(
    rows: pd.DataFrame, per_route: pd.DataFrame, per_band: pd.DataFrame
) -> pd.DataFrame:
    out = rows.assign(band=_band(rows["route_km"]))
    out = out.merge(per_route, on=["origin", "dest"], how="left", suffixes=("", "_route"))
    out = out.merge(per_band, on="band", how="left", suffixes=("", "_band"))
    for feature, how in ROUTE_RELATIVE.items():
        typical = out[f"{feature}_route"].fillna(out[f"{feature}_band"])
        out[f"route_{feature}"] = (
            out[feature] / typical.where(typical > 0) if how == "ratio" else out[feature] - typical
        )
    helper = [f"{f}_{s}" for f in ROUTE_RELATIVE for s in ("route", "band")]
    return out.drop(columns=[*helper, "band"]).fillna(
        {f"route_{f}": 1.0 if h == "ratio" else 0.0 for f, h in ROUTE_RELATIVE.items()}
    )


def train(rows: pd.DataFrame, trained_on: date) -> TrackModel:
    per_route, per_band = route_medians(rows)
    prepared = with_route_features(rows, per_route, per_band)
    forest = IsolationForest(n_estimators=TREES, random_state=SEED, n_jobs=-1)
    values = prepared[MODEL_FEATURES].to_numpy(float)
    forest.fit(values)
    threshold = float(np.quantile(forest.score_samples(values), FLAG_SHARE))
    return TrackModel(forest, threshold, trained_on, len(rows), per_route, per_band)


def explain(flagged: pd.DataFrame, reference: pd.DataFrame) -> list[str]:
    """For each flagged flight (from TrackModel.flag), the 2 model features most unusual
    compared with the reference flights (also prepared), e.g. 'route_path_ratio 2.1 (top
    0.05%)'. Ranks count ties as half, so a value most flights share (0 climb-descent cycles)
    is never 'unusual'."""
    texts = []
    for _, row in flagged.iterrows():
        parts = []
        for feature in MODEL_FEATURES:
            values = reference[feature].to_numpy(float)
            rank = float(np.mean(values < row[feature]) + np.mean(values == row[feature]) / 2)
            parts.append((abs(rank - 0.5), feature, row[feature], rank))
        parts.sort(reverse=True)
        texts.append(
            ", ".join(
                f"{f} {v:.3g} ({'top' if r >= 0.5 else 'bottom'} {100 * min(r, 1 - r):.2g}%)"
                for _, f, v, r in parts[:2]
            )
        )
    return texts


def save(lake: LakeStorage, model: TrackModel) -> str:
    key = f"{PREFIX}{model.trained_on.isoformat()}.joblib"
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    lake.write_bytes(key, buffer.getvalue())
    lake.write_bytes(
        f"{PREFIX}current",
        json.dumps({"key": key, "trained_on": model.trained_on.isoformat(),
                    "flights": model.flights, "threshold": model.threshold}).encode(),
    )  # fmt: skip
    return key


def load_current(lake: LakeStorage) -> TrackModel | None:
    if not lake.exists(f"{PREFIX}current"):
        return None
    pointer = json.loads(lake.read_bytes(f"{PREFIX}current"))
    model: TrackModel = joblib.load(io.BytesIO(lake.read_bytes(pointer["key"])))
    return model
