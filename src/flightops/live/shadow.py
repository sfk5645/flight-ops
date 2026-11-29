"""Shadow mode check: has the in-flight challenger done better than the champion, live?

The promotion gates judge a model on past test days. Shadow mode then judges it on the real
thing: for SHADOW_DAYS days predict_live scores every plane with both models (only the
champion's predictions are shown) and grading attaches the detected landings. This check
compares the two on exactly the same moments (same plane, same position), so neither gets
easier flights.

The challenger passes when, on those moments:
- beats_champion  lower pinball loss (accuracy and honest ranges in one number)
- coverage        P10..P90 holds 75-85% of landings (gates.COVERAGE_RANGE)
- no_band_worse   in no minutes-to-landing band is its P50 error more than BAND_MAX_WORSE_MIN
                  worse than the champion's (a model that's better on long flights must not
                  get worse in the last 15 minutes, where users look most)

The result is recorded on the challenger's version as tags (shadow, shadow_detail). Making it
champion is a separate, deliberate step (flows/release.py), never automatic.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

from flightops.live.grading import daily_key
from flightops.models.delay.inflight import band
from flightops.models.delay.metrics import score
from flightops.models.gates import COVERAGE_RANGE, Gate
from flightops.storage import LakeStorage

SHADOW_DAYS = 7
LOOKBACK_DAYS = 14  # how far back to look for shadow days (a missed daily run leaves a gap)
BAND_MAX_WORSE_MIN = 0.5
KEY = ["icao24", "first_air_time", "position_time"]
QUANTILES = ("p10", "p50", "p90")


@dataclass(frozen=True)
class ShadowResult:
    status: str  # passed | failed | waiting
    days: list[date]
    moments: int
    gates: list[Gate]
    table: pd.DataFrame  # scores per role and slice on the shared moments


def shared_moments(champion: pd.DataFrame, challenger: pd.DataFrame) -> pd.DataFrame:
    """Graded moments both models predicted, side by side (columns *_champion, *_challenger)."""
    columns = [*KEY, "minutes_to_landing", *(f"minutes_{q}" for q in QUANTILES)]
    a = champion.loc[champion["outcome"] == "graded", columns]
    b = challenger.loc[challenger["outcome"] == "graded", columns].drop(
        columns="minutes_to_landing"
    )
    return a.merge(b, on=KEY, suffixes=("_champion", "_challenger"))


def compare(both: pd.DataFrame) -> tuple[pd.DataFrame, list[Gate]]:
    both = both.assign(band=band(both["minutes_to_landing"].to_numpy()).to_numpy())
    rows = []
    for role in ("champion", "challenger"):
        slices = [("all", both), *((str(k), g) for k, g in both.groupby("band", observed=True))]
        for name, part in slices:
            scores = score(
                part["minutes_to_landing"].to_numpy(float),
                *(part[f"minutes_{q}_{role}"].to_numpy(float) for q in QUANTILES),
            )
            rows.append({"role": role, "slice": name, "moments": len(part), **scores})
    table = pd.DataFrame(rows)
    by: dict[tuple[str, str], dict[Any, Any]] = {
        (r["role"], r["slice"]): r for r in table.to_dict("records")
    }

    champ, chal = by[("champion", "all")], by[("challenger", "all")]
    gates = [
        Gate(
            "beats_champion",
            bool(chal["pinball"] < champ["pinball"]),
            f"pinball {chal['pinball']:.3f} vs champion {champ['pinball']:.3f};"
            f" P50 error {chal['mae']:.2f} vs {champ['mae']:.2f} min",
        ),
        Gate(
            "coverage",
            bool(COVERAGE_RANGE[0] <= chal["coverage"] <= COVERAGE_RANGE[1]),
            f"{chal['coverage']:.1%} inside P10-P90 (needs {COVERAGE_RANGE[0]:.0%}"
            f"-{COVERAGE_RANGE[1]:.0%})",
        ),
    ]
    worse = []
    for name in table.loc[table["slice"] != "all", "slice"].unique():
        gap = by[("challenger", name)]["mae"] - by[("champion", name)]["mae"]
        if gap > BAND_MAX_WORSE_MIN:
            worse.append(f"{name} min: +{gap:.2f}")
    gates.append(
        Gate(
            "no_band_worse",
            not worse,
            ", ".join(worse) or f"every band within {BAND_MAX_WORSE_MIN} min of the champion",
        )
    )
    return table, gates


def shadow_check(lake: LakeStorage, today: date, challenger_version: str) -> ShadowResult:
    """Compare the challenger with the champion over its newest SHADOW_DAYS graded days."""
    frames, days = [], []
    for back in range(1, LOOKBACK_DAYS + 1):
        day = today - timedelta(days=back)
        if not (lake.exists(daily_key(day, "challenger")) and lake.exists(daily_key(day))):
            continue
        challenger = lake.read_parquet(daily_key(day, "challenger")).to_pandas()
        challenger = challenger[challenger["model_version"] == challenger_version]
        both = shared_moments(lake.read_parquet(daily_key(day)).to_pandas(), challenger)
        if len(both):
            frames.append(both)
            days.append(day)
        if len(days) == SHADOW_DAYS:
            break

    if len(days) < SHADOW_DAYS:
        return ShadowResult("waiting", sorted(days), sum(map(len, frames)), [], pd.DataFrame())
    both = pd.concat(frames, ignore_index=True)
    table, gates = compare(both)
    status = "passed" if all(g.passed for g in gates) else "failed"
    return ShadowResult(status, sorted(days), len(both), gates, table)
