import gzip
from datetime import date

import pyarrow as pa

from flightops.ingestion.live_weather import as_bronze, parse_cache, silver_key, store
from flightops.storage import LakeStorage

HEADER = (
    "raw_text,station_id,observation_time,latitude,longitude,temp_c,dewpoint_c,wind_dir_degrees,"
    "wind_speed_kt,wind_gust_kt,visibility_statute_mi,altim_in_hg,sea_level_pressure_mb,"
    "corrected,auto,auto_station,maintenance_indicator_on,no_signal,lightning_sensor_off,"
    "freezing_rain_sensor_off,present_weather_sensor_off,wx_string,sky_cover,cloud_base_ft_agl,"
    "sky_cover,cloud_base_ft_agl,sky_cover,cloud_base_ft_agl,sky_cover,cloud_base_ft_agl,"
    "flight_category,three_hr_pressure_tendency_mb,maxT_c,minT_c,maxT24hr_c,minT24hr_c,"
    "precip_in,pcp3hr_in,pcp6hr_in,pcp24hr_in,snow_in,vert_vis_ft,metar_type,elevation_m"
)


def row(raw: str, station: str, time: str, wind: str, gust: str, vis: str, wx: str,
        layers: list[tuple[str, str]], vert_vis: str = "") -> str:  # fmt: skip
    sky = [cell for layer in layers for cell in layer] + [""] * (8 - 2 * len(layers))
    cells = [f'"{raw}"', station, time, "0", "0", "", "", "", wind, gust, vis, "", "", "", "",
             "", "", "", "", "", "", wx, *sky, "", "", "", "", "", "", "", "", "", "", "",
             vert_vis, "METAR", "0"]  # fmt: skip
    return ",".join(cells)


CACHE = gzip.compress(
    "\n".join(
        [
            HEADER,
            row("METAR KORD 292151Z 16004KT 10SM CLR 12/01 A2998 RMK AO2", "KORD",
                "2026-11-29T21:51:00.000Z", "4", "", "10+", "", []),
            row("METAR KJFK 292151Z 18012G25KT 1/2SM +TSRA VV003 A2998", "KJFK",
                "2026-11-29T21:51:00.000Z", "12", "25", "0.5", "+TSRA", [("OVX", "")], "300"),
            row("METAR EGLL 292150Z 24009KT 9999 FEW020 09/06 Q1018", "EGLL",
                "2026-11-29T21:50:00.000Z", "9", "", "6+", "", [("FEW", "2000")]),
        ]
    ).encode()
)  # fmt: skip
AIRPORTS = pa.table({"iata": ["ORD", "JFK", "LHR"], "icao": ["KORD", "KJFK", "EGLL"]})
STATIONS = {"KORD": "ORD", "KJFK": "JFK"}


def test_reports_are_put_in_iem_shape() -> None:
    rows = {r["station"]: r for r in parse_cache(CACHE)}
    assert rows["KORD"]["valid"] == "2026-11-29 21:51"
    assert rows["KORD"]["vsby"] == "10"
    assert rows["KORD"]["skyc1"] == "CLR"  # clear sky read from the report text
    assert (rows["KJFK"]["skyc1"], rows["KJFK"]["skyl1"]) == ("VV", "300")
    assert rows["KJFK"]["gust"] == "25"


def test_only_new_reports_are_added_and_flags_match_training(lake: LakeStorage) -> None:
    bronze = as_bronze(parse_cache(CACHE), STATIONS)
    assert sorted(bronze.column("station").to_pylist()) == ["JFK", "ORD"]
    assert store(lake, bronze, AIRPORTS) == {date(2026, 11, 29): 2}
    assert store(lake, bronze, AIRPORTS) == {}  # nothing new the second time

    silver = {
        r["airport"]: r for r in lake.read_parquet(silver_key(date(2026, 11, 29))).to_pylist()
    }
    assert silver["ORD"]["flight_category"] == "VFR"
    assert silver["JFK"]["flight_category"] == "LIFR"
    assert silver["JFK"]["thunderstorm"] is True
