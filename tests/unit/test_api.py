from datetime import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

from flightops import api
from flightops.live.lookup import BadQueryError, FlightQuery


class FakeLookup:
    version = "4"

    def predict(self, query: FlightQuery) -> dict[str, Any]:
        if query.origin == "XXX":
            raise BadQueryError("unknown airport XXX")
        return {
            "flight": f"{query.carrier}{query.flight_number}",
            "departure": query.departure_local,
        }


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(api, "predep", lambda: FakeLookup())
    return TestClient(api.app)


PARAMS = {"carrier": "dl", "flight_number": 1184, "origin": "atl", "dest": "lga",
          "departure": "2026-11-30T15:00", "arrival": "2026-11-30T17:10"}  # fmt: skip


def test_predep_passes_the_flight_in_local_time(client: TestClient) -> None:
    response = client.get("/predep", params=PARAMS)
    assert response.status_code == 200
    assert response.json() == {"flight": "DL1184", "departure": "2026-11-30T15:00:00"}


def test_bad_requests_get_a_clear_error(client: TestClient) -> None:
    assert client.get("/predep", params=PARAMS | {"origin": "XXX"}).json() == {
        "detail": "unknown airport XXX"
    }
    assert client.get("/predep", params=PARAMS | {"flight_number": -1}).status_code == 422
    assert client.get("/predep", params={"carrier": "DL"}).status_code == 422


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"predep_model_version": "4"}


def test_local_time_with_an_offset_is_read_as_local(client: TestClient) -> None:
    response = client.get("/predep", params=PARAMS | {"departure": "2026-11-30T15:00:00-05:00"})
    assert response.json()["departure"] == datetime(2026, 11, 30, 15).isoformat()
