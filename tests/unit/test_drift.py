import numpy as np
import pandas as pd

from flightops.monitoring import drift


def frame(n: int, shift: float = 0.0, dest: str = "ATL", seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {c: rng.normal(100 + shift, 10, n) for c in drift.FEATURES}
    data |= {c: [dest] * n for c in ("carrier", "origin", "dest")}
    return pd.DataFrame(data)


def test_same_distribution_is_stable_a_shifted_one_drifts() -> None:
    ref = drift.profile(frame(20_000))
    same = drift.compare(ref, frame(5_000, seed=8)).set_index("feature")
    assert (same["status"] == "stable").all()
    moved = drift.compare(ref, frame(5_000, shift=8, dest="LAX", seed=8)).set_index("feature")
    assert moved.loc["dest_distance_km", "status"] == "drifted"
    assert moved.loc["dest", "status"] == "drifted"  # a new airport mix
    assert moved.loc["dest_flight_category", "group"] == "weather"


def test_calendar_inputs_are_not_compared() -> None:
    assert "dest_hour_local" not in drift.FEATURES
    assert "dest_weekday_local" not in drift.FEATURES


def test_shares_count_missing_values_apart() -> None:
    shares = drift.shares_of_numbers(pd.Series([1.0, 5.0, None, 9.0]), np.array([4.0, 8.0]))
    assert shares == [0.25, 0.25, 0.25, 0.25]
    assert drift.psi([0.5, 0.5], [0.5, 0.5]) == 0.0
