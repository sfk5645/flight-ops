from datetime import UTC, date, datetime, timedelta
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from flightops.live.grading import daily_key
from flightops.live.shadow import SHADOW_DAYS, compare, shadow_check, shared_moments
from flightops.models.registry import INFLIGHT, PREDEP
from flightops.models.release import ReleaseRefusedError, promote, rollback
from flightops.storage import LakeStorage

T0 = datetime(2026, 12, 1, tzinfo=UTC)


def graded(
    minutes: np.ndarray, error: np.ndarray, version: str, spread: float = 5.0
) -> pd.DataFrame:
    n = len(minutes)
    p50 = minutes + error
    return pd.DataFrame(
        {
            "icao24": [f"{i:06x}" for i in range(n)],
            "first_air_time": [T0] * n,
            "position_time": [T0 + timedelta(minutes=1)] * n,
            "minutes_to_landing": minutes,
            "minutes_p10": p50 - spread,
            "minutes_p50": p50,
            "minutes_p90": p50 + spread,
            "outcome": ["graded"] * n,
            "model_version": [version] * n,
        }
    )


RNG = np.random.default_rng(0)
MINUTES = RNG.uniform(1, 200, 2000)
NOISE = RNG.normal(0, 4, 2000)


def gates_of(champion: pd.DataFrame, challenger: pd.DataFrame) -> dict[str, bool]:
    _, gates = compare(shared_moments(champion, challenger))
    return {g.name: g.passed for g in gates}


def test_a_better_challenger_passes() -> None:
    champion = graded(MINUTES, NOISE * 1.5, "3")
    challenger = graded(MINUTES, NOISE, "4")
    assert gates_of(champion, challenger) == {
        "beats_champion": True, "coverage": True, "no_band_worse": True,
    }  # fmt: skip


def test_better_overall_but_worse_near_landing_fails() -> None:
    champion = graded(MINUTES, NOISE, "3")
    near = MINUTES < 15
    # much better on long flights, 4 minutes off in the last 15
    challenger = graded(MINUTES, np.where(near, NOISE + 4, NOISE * 0.5), "4")
    result = gates_of(champion, challenger)
    assert result["beats_champion"] and not result["no_band_worse"]


def test_shadow_waits_for_seven_days(lake: LakeStorage) -> None:
    today = date(2026, 12, 10)
    for back in range(1, SHADOW_DAYS):  # one day short
        day = today - timedelta(days=back)
        lake.write_parquet(daily_key(day), pa.Table.from_pandas(graded(MINUTES, NOISE, "3")))
        lake.write_parquet(
            daily_key(day, "challenger"), pa.Table.from_pandas(graded(MINUTES, NOISE, "4"))
        )
    result = shadow_check(lake, today, "4")
    assert result.status == "waiting" and len(result.days) == SHADOW_DAYS - 1
    # predictions of another challenger version don't count either
    assert shadow_check(lake, today, "5").days == []


@pytest.fixture
def client(tmp_path, monkeypatch) -> Any:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(tmp_path.as_uri())
    client = mlflow.MlflowClient()
    for name in (INFLIGHT, PREDEP):
        client.create_registered_model(name)
        for _ in range(3):
            client.create_model_version(name, source=str(tmp_path))
        client.set_registered_model_alias(name, "champion", "1")
        client.set_registered_model_alias(name, "challenger", "1")
    yield client
    mlflow.set_tracking_uri(None)


def passed(client: Any, name: str, version: str, *checks: str) -> None:
    for check in checks:
        client.set_model_version_tag(name, version, check, "passed")


def champion(client: Any, name: str) -> str:
    return str(client.get_model_version_by_alias(name, "champion").version)


def test_in_flight_release_needs_gates_and_shadow(client: Any) -> None:
    passed(client, INFLIGHT, "2", "gates")
    with pytest.raises(ReleaseRefusedError, match="shadow=not run"):
        promote(client, INFLIGHT, "2")
    passed(client, INFLIGHT, "2", "shadow")
    assert promote(client, INFLIGHT, "2") == "1"
    assert champion(client, INFLIGHT) == "2"


def test_pre_departure_release_needs_gates_only(client: Any) -> None:
    with pytest.raises(ReleaseRefusedError, match="gates=not run"):
        promote(client, PREDEP, "2")
    passed(client, PREDEP, "2", "gates")
    promote(client, PREDEP, "2")
    assert champion(client, PREDEP) == "2"


def test_rollback_goes_back_one_step_only(client: Any) -> None:
    passed(client, PREDEP, "2", "gates")
    promote(client, PREDEP, "2")
    assert rollback(client, PREDEP) == ("2", "1")
    assert champion(client, PREDEP) == "1"
    assert client.get_model_version(PREDEP, "2").tags["rolled_back"] == "true"
    with pytest.raises(ReleaseRefusedError, match="no previous champion"):
        rollback(client, PREDEP)
