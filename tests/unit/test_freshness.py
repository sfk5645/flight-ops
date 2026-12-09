from datetime import UTC, date, datetime, timedelta

from flightops.monitoring.freshness import Facts, evaluate, expected_daily_day

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)


def facts(**change: object) -> Facts:
    recent = NOW - timedelta(minutes=6)
    base = {"now": NOW, "newest_snapshot": recent, "newest_prediction": recent,
            "anomalies_written": recent, "live_weather_written": recent,
            "daily_files": {"tracked flights": True, "live accuracy scores": True},
            "expected_day": date(2026, 12, 7), "lake_bytes": 5 * 10**9}  # fmt: skip
    return Facts(**(base | change))  # type: ignore[arg-type]


def failing(f: Facts) -> list[str]:
    return [c.name for c in evaluate(f) if not c.ok]


def test_everything_fresh_passes() -> None:
    assert failing(facts()) == []


def test_a_stopped_five_minute_job_fails_after_a_few_missed_runs() -> None:
    # one or two missed runs happen; 25 minutes of silence is a stopped pipeline
    assert failing(facts(newest_prediction=NOW - timedelta(minutes=15))) == []
    assert failing(facts(newest_prediction=NOW - timedelta(minutes=25))) == [
        "in-flight predictions"
    ]
    assert failing(facts(newest_snapshot=None)) == ["OpenSky snapshots"]


def test_a_missing_daily_file_and_a_full_lake_fail() -> None:
    f = facts(daily_files={"tracked flights": True, "live accuracy scores": False},
              lake_bytes=9 * 10**9)  # fmt: skip
    assert failing(f) == ["live accuracy scores", "storage"]


def test_the_daily_job_gets_until_21_utc_for_yesterday() -> None:
    assert expected_daily_day(datetime(2026, 12, 9, 20, 30, tzinfo=UTC)) == date(2026, 12, 7)
    assert expected_daily_day(datetime(2026, 12, 9, 21, 0, tzinfo=UTC)) == date(2026, 12, 8)
