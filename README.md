# flight-ops

A side project that predicts US flight delays and spots unusual flight behavior from live ADS-B data, built end to end on free tiers: data pipelines, two production ML models with a release process, anomaly detection, and monitoring. It costs $0 a month to run.

**What it does**

- **Before takeoff:** how late will this flight arrive? You enter the scheduled times from your booking; it predicts minutes late as a range (P10–P90), because "probably 10–40 min late" is more useful than "23 min late".
- **In the air:** when will this plane land? Every 5 minutes, for every tracked plane heading to a US airport.
- **Unusual flights:** emergencies, holding patterns, diversions, returns, lost signals, airport slowdowns, and flight paths a model finds rare, worldwide wherever receivers see planes.

| Flight lookup | Live map | Status |
|---|---|---|
| ![Flight lookup: predicted minutes late with a range and the reasons](docs/images/lookup.png) | ![Live map of tracked planes](docs/images/map.png) | ![Status page: data freshness and model release](docs/images/status.png) |

## Results

All numbers were measured on data the models never trained on. Details are in [`docs/model_card.md`](docs/model_card.md).

**Pre-departure delay** (1 hour before departure, US domestic, test months Aug–Oct 2026, 1.78M flights)

| Predictor | Typical error (P50) | Within 15 min | Range catches the answer |
|---|---|---|---|
| Always "on time" | 26.7 min | | |
| Route + hour history | 25.5 min | | |
| **LightGBM quantile model (v6)** | **22.1 min** | **63.9%** | **78.8%** |

Even knowing the *actual* departure delay only gets you to about 10 minutes, so low 20s is a realistic target before takeoff. Live, 15 of the 51 inputs come from our own tracking instead of BTS; measured on a month both cover, that costs 0.3 minutes ([`docs/predep_skew.md`](docs/predep_skew.md)).

**Time to landing** (planes in the air)

| Predictor | Typical error (P50) | Within 5 min | Range catches the answer |
|---|---|---|---|
| Route's usual air time − time flown (test days Dec 2–7) | 29.4 min | 29.8% | 71.3% |
| Model v3, live Dec 10–26 (8.3M predictions) | 6.8 min | 65.7% | 75.1% |
| **Model v4, live Dec 10–26 (same predictions)** | **6.5 min** | **67.5%** | **79.4%** |

v4 adds destination weather and newer data. It ran in shadow mode next to v3 for 17 days, beat it every day, and replaced it on Dec 27. In the last 15 minutes before landing the error is about 2.5 minutes. For planes heading into a thunderstorm, v4 cuts the error from 12.5 to 11.0 minutes, and its range catches the landing 73% of the time instead of 53%.

**Tracking quality** (checked against official BTS records for three days in August 2026): our tracking finds 90% of US airline flights, and 98.7% of observed landing times are within 2 minutes of BTS's ([`docs/landing_validation.md`](docs/landing_validation.md)).

**Unusual-flight alarms:** the first rules raised about 640 alarms a day, almost all noise. Tuning brought that to 20–35 on quiet days, more when storms hit (108 on Christmas Eve, mostly real). Each round checked real cases first: planes parked at the gate sending one garbled position, signal gaps that were just receiver coverage, emergency codes followed by perfectly normal flights. Routine events are still recorded, just not raised as alarms. Four review rounds (118 alarms checked against what happened next, with weather reports and the planes' later flights) took the share of real alarms from 35% to about 70%; holding, diversion and return alarms are right about 2 times in 3 or better: see [docs/anomaly_precision.md](docs/anomaly_precision.md).

## How it works

```mermaid
flowchart TB
    A["Free data<br/>OpenSky live positions, BTS monthly flights, airport weather"]
    B["Every 5 minutes, GitHub Actions<br/>snapshot, track flights, predict landings, flag anomalies"]
    C["Cloudflare R2 Parquet lake<br/>bronze, silver, gold with dbt and DuckDB"]
    D["Daily job<br/>build yesterday flights, grade predictions, drift and shadow checks"]
    E["Training and release gates<br/>weekly in-flight, monthly pre-departure"]
    F["MLflow registry on DagsHub<br/>champion and challenger"]
    G["Local web app, FastAPI<br/>lookup, live map, alarms, status"]
    H["Hourly watchdog<br/>emails the owner if data stops"]
    A --> B
    B --> C
    C --> D
    D --> C
    C --> E
    E --> F
    F -- "models" --> B
    C --> G
    C -.-> H
```

- **Lake:** Parquet in Cloudflare R2, in bronze (raw), silver (typed and validated, bad rows to quarantine) and gold (dbt models on DuckDB) layers. Every dataset keeps a rolling window, so the lake stays a fixed size (about 5 GB, under the 10 GB free tier).
- **Tracking:** 5-minute OpenSky snapshots become flights: takeoff and landing detection, airport matching (including landings inferred when a plane drops out of coverage), and callsign → airline mapping.
- **Models:** LightGBM quantile regression for P10/P50/P90, with the range calibrated per horizon on validation data. Training rows are built in dbt, and every input is point-in-time: a dbt test recomputes sampled rows from scratch, and it fails when a leak is deliberately introduced.
- **Training/serving parity:** live inputs are computed by separate code, so parity checks replay past moments through the live code and compare them with training rows input by input.

### Releasing a model

1. **Gates:** a new version must beat both baselines and the current champion; keep its range between 75 and 85%; not make any top-20 airport or airline more than 2 minutes worse; pass common-sense tests (a destination thunderstorm never makes a landing *earlier*); match the serving signature; and score 10,000 rows in under a minute.
2. **Shadow mode:** the challenger predicts live next to the champion for 7 days. Only the champion's predictions are used, and both are graded against real landings every evening.
3. **Promote or roll back** with one command. A practice challenger failed shadow mode in December (worse in the last 15 minutes before landing) and never reached users, which is the point.

### Monitoring

- **Watchdog (hourly):** checks that every pipeline step is still writing fresh data and that storage is under 8 GB. If not, the run fails and GitHub emails the owner.
- **Live accuracy (daily):** yesterday's predictions graded against observed landings, by minutes to landing and by whether the destination guess was right.
- **Drift (daily):** PSI of live inputs against the training data, so a shifted world shows up before accuracy drops.
- **Status page and live map:** pages of the local web app over the same data.

### The local web app

One FastAPI server on the laptop (no hosting, to stay at $0) with four pages behind a menu:
**flight lookup** (enter a flight and its scheduled times; get minutes late as a range with the
reasons, and the landing time if it's already in the air), **live map** (every tracked plane and
current alarms, refreshing every 5 minutes), **alarms** (recent alarms with Real/False buttons
that feed the precision numbers) and **status** (the monitoring above).

## Running it

You'll need [uv](https://docs.astral.sh/uv/) and an R2 bucket. Setup for every service is in [`docs/setup.md`](docs/setup.md); keys go in a `.env` file.

```bash
uv sync
uv run pytest

# historical data and the dbt tables (safe to re-run)
uv run --env-file .env python -m flightops.flows.bts_history --start 2024-09 --end 2026-08
uv run --env-file .env dbt build --project-dir dbt --profiles-dir dbt

# the local web app at http://localhost:8000: flight lookup, live map, alarms, status
uv run --env-file .env uvicorn flightops.api:app --port 8000
```

## Known limitations

- **No live schedule feed.** Minutes late needs the scheduled times you enter. Guessing them from BTS was right within 5 minutes only 8% of the time ([`docs/schedule_match_rate.md`](docs/schedule_match_rate.md)).
- **The in-flight model guesses the destination** from where the same flight number usually goes. When the guess is wrong (about 4% of the time), predictions are off by about 35 minutes. This is the largest remaining error.
- **Coverage:** ADS-B is thin over oceans and at small regional airports; signal-loss alarms only fire where planes are normally tracked.
- **5-minute batches, not streaming**, and no public demo: the API runs locally to stay at $0.
- **Rolling windows:** raw positions are kept 3 days, daily results 90 days, BTS 24 months.

## Layout

- `src/flightops/`: ingestion, cleaning, tracking, features, models, live scoring, anomaly rules, monitoring, flows
- `dbt/`: gold tables and data tests, including the point-in-time tests
- `tests/`: unit tests
- `docs/`: setup, model card, validation write-ups, [runbooks](docs/runbooks/README.md) for every alert
- `.github/workflows/`: CI and the 5-minute, daily, hourly and manual pipelines

## Data sources

- US flight history: [BTS On-Time Performance](https://www.transtats.bts.gov/) (US Department of Transportation)
- Airports: [OurAirports](https://ourairports.com/data/); airlines: [OpenFlights](https://openflights.org/data)
- Live aircraft positions: [The OpenSky Network](https://opensky-network.org), used under its terms for non-profit research and education. Matthias Schäfer, Martin Strohmeier, Vincent Lenders, Ivan Martinovic and Matthias Wilhelm. "Bringing up OpenSky: A large-scale ADS-B sensor network for research". In *Proceedings of the 13th IEEE/ACM International Symposium on Information Processing in Sensor Networks (IPSN)*, pages 83–94, April 2014.
- Airport weather history: [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/), Iowa State University (ASOS/METAR archive)
- Live airport weather: [NOAA Aviation Weather Center](https://aviationweather.gov/) (current METARs)
- Historical aircraft positions (landing validation and training backfill): [adsb.lol](https://adsb.lol) daily history, [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/)

No aircraft identifiers from OpenSky appear in this repository or its documentation.
