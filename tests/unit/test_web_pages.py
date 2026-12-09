import pytest
from fastapi.testclient import TestClient

from flightops.api import app

client = TestClient(app)


@pytest.mark.parametrize("path", ["/", "/map", "/alarms", "/status", "/review"])
def test_every_page_is_served_with_the_menu(path: str) -> None:
    response = client.get(path)
    assert response.status_code == 200
    assert '<script src="/web/nav.js"></script>' in response.text


def test_the_menu_script_is_served_and_links_every_page() -> None:
    script = client.get("/web/nav.js")
    assert script.status_code == 200
    for path in ('"/"', '"/map"', '"/alarms"', '"/status"'):
        assert path in script.text


def test_inflight_needs_a_callsign_or_a_flight() -> None:
    assert client.get("/inflight").status_code == 422
