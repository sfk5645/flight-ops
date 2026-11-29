from datetime import UTC, datetime, timedelta
from typing import Any

import pyarrow as pa
import pytest

from flightops.ingestion.opensky import SCHEMA, snapshot_key
from flightops.live import champion
from flightops.live.window import hour_key, latest_snapshot, window_positions
from flightops.storage import LakeStorage

START = datetime(2026, 11, 9, 10, tzinfo=UTC)


def store_snapshots(lake: LakeStorage, first: datetime, count: int) -> list[int]:
    times = [int((first + timedelta(minutes=5 * n)).timestamp()) for n in range(count)]
    for t in times:
        row: dict[str, Any] = {
            "snapshot_time": t,
            "icao24": "a00001",
            "time_position": t,
            "latitude": 40.0,
            "longitude": -80.0,
            "on_ground": False,
        }
        lake.write_parquet(snapshot_key(t), pa.Table.from_pylist([row], schema=SCHEMA))
    return times


def test_window_reads_every_snapshot_in_range_and_bundles_finished_hours(
    lake: LakeStorage,
) -> None:
    times = store_snapshots(lake, START, 36)  # 10:00 .. 12:55
    end = datetime.fromtimestamp(times[-1], UTC)
    assert latest_snapshot(lake, end + timedelta(minutes=2)) == end

    start = START + timedelta(minutes=20)
    first = window_positions(lake, start, end)
    assert first.column("snapshot_time").to_pylist() == [t for t in times if t >= start.timestamp()]
    # 10:00 and 11:00 are finished (12:55 is past 12:10); 12:00 is still running
    assert lake.exists(hour_key(START)) and lake.exists(hour_key(START + timedelta(hours=1)))
    assert not lake.exists(hour_key(START + timedelta(hours=2)))

    # the next run reads the bundles, not the raw snapshots of those hours
    lake.delete([snapshot_key(t) for t in times[:24]])
    again = window_positions(lake, start, end)
    assert again.column("snapshot_time").to_pylist() == first.column("snapshot_time").to_pylist()


def test_an_hour_is_not_bundled_until_it_has_settled(lake: LakeStorage) -> None:
    store_snapshots(lake, START, 14)  # 10:00 .. 11:05: 11:05 < 11:10
    window_positions(lake, START, START + timedelta(minutes=65))
    assert not lake.exists(hour_key(START))


class _Unreachable:
    def get_model_version_by_alias(self, name: str, alias: str) -> Any:
        raise ConnectionError("registry down")


def test_unreachable_registry_falls_back_to_the_last_served_version(
    lake: LakeStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mlflow

    monkeypatch.setattr(mlflow, "MlflowClient", _Unreachable)
    with pytest.raises(ConnectionError):
        champion.champion_version(lake, "inflight-landing")
    lake.write_bytes(champion.serving_key("inflight-landing"), b"3")
    assert champion.champion_version(lake, "inflight-landing") == "3"
