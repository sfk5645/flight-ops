import pyarrow as pa
import pytest

from flightops.features.predep import history_inputs

M = 2026 * 12 + 11 - 1  # November 2026: published months are Jun (M-5) .. Aug (M-3)


def totals(kind: str, month: int, n: int, total: float, late15: int, **key: object) -> dict:
    row = dict.fromkeys(["carrier", "flight_number", "origin", "dest", "hour_local"])
    row |= {"kind": kind, "month_index": month, "n": n, "total": total, "late15": late15}
    return row | key


HISTORY = pa.Table.from_pylist(
    [
        totals("route", M - 3, 100, 1000.0, 20, origin="ATL", dest="LGA"),  # Aug: avg 10
        totals("route", M - 5, 100, 3000.0, 40, origin="ATL", dest="LGA"),  # Jun: avg 30
        totals("route", M - 2, 100, 9000.0, 90, origin="ATL", dest="LGA"),  # Sep: not published
        totals("route", M - 6, 100, 9000.0, 90, origin="ATL", dest="LGA"),  # May: too old
        totals("carrier", M - 4, 10, 50.0, 1, carrier="DL"),
        totals("origin_hour", M - 3, 4, 40.0, 1, origin="ATL", hour_local=9),
        totals("origin_hour", M - 3, 4, 99.0, 4, origin="ATL", hour_local=10),
    ]
)


def test_history_uses_only_published_months_with_training_rounding() -> None:
    flights = pa.Table.from_pylist(
        [
            {
                "carrier": "DL",
                "flight_number": 1184,
                "origin": "ATL",
                "dest": "LGA",
                "sched_dep_hour_local": 9,
                "sched_arr_hour_local": 11,
                "month_index": M,
            }
        ]  # fmt: skip
    )
    row = history_inputs(flights, HISTORY).to_pylist()[0]
    assert row["route_flights_3m"] == 200
    assert row["route_delay_1m"] == pytest.approx(10.0)
    assert row["route_delay_3m"] == pytest.approx(20.0)
    assert row["route_late15_3m"] == pytest.approx(0.3)
    assert row["carrier_delay_1m"] is None  # no flights in the newest published month
    assert row["carrier_delay_3m"] == pytest.approx(5.0)
    assert row["origin_hour_dep_delay_3m"] == pytest.approx(10.0)  # 09:00, not 10:00
    assert row["flight_flights_3m"] is None and row["dest_hour_arr_delay_3m"] is None
