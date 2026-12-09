# One-time setup

These steps need a human: creating accounts and clicking through dashboards.
Cloudflare is the only account that takes a card. If any other service asks for one, stop and find
a free alternative.

## Accounts, by the phase that needs them

| Service | Used for | Needed in phase | Card? |
|---|---|---|---|
| GitHub | Code, CI, scheduled jobs (Actions) | 0 | No |
| Cloudflare | R2 data lake | 0 | Yes (R2 free tier: 10 GB) |
| Prefect Cloud | Flow run history | 3 | No |
| OpenSky | Live positions | 3 | No. Read OpenSky's terms of use first |
| cron-job.org | Starts the 5-minute, daily and hourly watchdog workflows on time | 3 | No |
| DagsHub | MLflow tracking and registry | 4 | No |
| Grafana Cloud | Pipeline dashboards and alerts | 7 | No |

## Phase 0: Cloudflare R2

### 1. Enable R2

Sign up at Cloudflare, open **R2 Object Storage**, and enable it (asks for a card).
Note your **account ID** (R2 overview page, right side).

### 2. Create the bucket

**R2 > Create bucket**:
- Name: `flight-ops-lake`
- Location: Automatic, or a location hint of Eastern North America (close to GitHub's runners)
- Storage class: Standard

### 3. Add the 3-day expiry rule

Raw 5-minute position snapshots add about 110 MB a day. The daily job turns each day into small
per-flight results the evening after (once every flight that took off that day has landed), so
the raw files are only needed for a couple of days. This rule deletes them after 3 days: one day
of slack, so a failed daily run can be retried the next evening. That keeps them at ~330 MB,
well under the 10 GB free tier. Everything else is
trimmed to a rolling window by `flightops.flows.prune_lake` (see `src/flightops/retention.py`).

**flight-ops-lake > Settings > Object lifecycle rules > Add rule**:
- Rule name: `expire-raw-positions`
- Applies to objects with prefix: `bronze/opensky_states/`
- Action: delete objects **3 days** after upload

### 4. Create an API token for the code

**R2 > Manage API tokens > Create API token**:
- Permissions: **Object Read & Write**
- Specify bucket: `flight-ops-lake` only

Copy the **Access Key ID** and **Secret Access Key** right away. The secret is shown only once.

### 5. Store the credentials

- **Local:** `cp .env.example .env` and fill in `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`,
  `R2_SECRET_ACCESS_KEY`.
- **GitHub Actions:** add the same three under Settings > Secrets and variables > Actions > Secrets.
  Nothing uses them until Phase 1.

## Phase 3: 5-minute timer

GitHub's built-in `schedule:` trigger is best-effort: when we tried it, the 5-minute snapshot
workflow ran once in 16 hours. So a free external timer, cron-job.org, starts the workflow
through GitHub's API instead.

### 1. Create a fine-grained token (GitHub, as the repo owner)

**Settings > Developer settings > Personal access tokens > Fine-grained tokens > Generate new token**:
- Name: `cron-job-snapshot`
- Repository access: **Only select repositories** > `flight-ops`
- Permissions: **Actions: Read and write** (Metadata: Read-only is added automatically)

The token can only start, cancel and re-run workflows in this repo. Copy it right away; it is
shown only once.

### 2. Create the job (cron-job.org)

**Cronjobs > Create cronjob**:
- URL: `https://api.github.com/repos/sfk5645/flight-ops/actions/workflows/opensky-snapshot.yml/dispatches`
- Schedule: every 5 minutes
- Advanced > Request method: `POST`
- Advanced > Headers:
  - `Authorization`: `Bearer <token>`
  - `Accept`: `application/vnd.github+json`
  - `X-GitHub-Api-Version`: `2022-11-28`
  - `Content-Type`: `application/json`
- Advanced > Request body: `{"ref":"main"}`
- Notify on failure: on (an expired or deleted token shows up as failures)

A successful call returns `204`, and a `workflow_dispatch` run appears in the Actions tab.

### 3. Create the daily job (cron-job.org)

Same token and headers as step 2, with:
- URL: `https://api.github.com/repos/sfk5645/flight-ops/actions/workflows/daily.yml/dispatches`
- Schedule: every day at **20:00 UTC** (set the job's time zone to UTC)
- Request body: `{"ref":"main"}`

It builds the previous UTC day's `silver/tracked_flights` and `silver/track_points` files once
every flight that took off that day has landed, then runs `prune_lake`. To rebuild a specific day, run the `daily`
workflow by hand from the Actions tab and enter the date.

### 4. Create the hourly watchdog job (cron-job.org)

Same token and headers as step 2, with:
- URL: `https://api.github.com/repos/sfk5645/flight-ops/actions/workflows/watchdog.yml/dispatches`
- Schedule: every hour (any minute, e.g. :41)
- Request body: `{"ref":"main"}`

The `watchdog` workflow fails when data stops flowing (snapshots, predictions, flags or live
weather over 20 minutes old, a daily output missing after 21:00 UTC, storage over 8 GB), and
GitHub emails the owner about failed runs. Check that GitHub's emails for Actions are on:
**Settings > Notifications > Actions > Notify me for failed workflows only** (email). The
workflow also has a 3-hourly GitHub `schedule:` as a backup, in case cron-job.org itself stops.

## Backfilling in-flight training examples (adsb.lol)

The `backfill` workflow turns past days of adsb.lol history into
`silver/adsblol_tracked_flights` and `silver/adsblol_track_points` (kept 90 days). Start it by
hand: Actions tab → **backfill** → **Run workflow**, enter the first and last UTC day. adsb.lol
must already have published the day after the last one (usually a day later). Each day's ~4 GB
archive is streamed on GitHub's machine and nothing is stored but the results.

## Phase 5: live landing predictions

The `opensky-snapshot` workflow also predicts landing times for every tracked plane in the air
(`flows/predict_live.py`). It needs to read the model registry on DagsHub, so add three
repository secrets (GitHub repo → **Settings** → **Secrets and variables** → **Actions** →
**New repository secret**), with the same values as in your local `.env`:

| Name | Value |
|---|---|
| `MLFLOW_TRACKING_URI` | `https://dagshub.com/<user>/flight-ops.mlflow` |
| `MLFLOW_TRACKING_USERNAME` | your DagsHub username |
| `MLFLOW_TRACKING_PASSWORD` | your DagsHub token |

Until they exist the prediction step is skipped (snapshots are still stored). Predictions land in
`silver/inflight_predictions/date=D/<snapshot time>.parquet`. Each model version is copied once
from DagsHub into R2 (`models/`), so runs don't download it every 5 minutes; releasing or rolling
back a model is moving the `champion` alias on DagsHub.

### Using the local API

On your laptop, from the repo folder:

```
uv run --env-file .env uvicorn flightops.api:app --port 8000
```

Wait for "Application startup complete" (the first request loads the model and tables, ~30 s),
then open http://localhost:8000/docs: each endpoint has a **Try it out** button.

- **/predep**: airline (2 letters, as BTS codes it; BTS currently reports AA, AS, B6, DL, F9,
  G4, MQ, OH, OO, UA, WN, YX), flight number, airports, and the scheduled departure and arrival in local
  time from your booking. Returns minutes late at arrival (P10 / P50 / P90: 80% of the time the
  real delay falls between P10 and P90) and the main reasons. Most accurate within the hour
  before departure.
- **/inflight**: a callsign as broadcast (e.g. DAL1184); optionally the scheduled arrival
  (local) to also get minutes late.

- **/anomalies/now**: unusual flights flagged in the latest 5-minute run (emergency codes,
  holding, diversions and returns, lost signal, airport slowdowns).
- **/anomalies/events**: flags of the last few days (5-minute rules plus the daily job's
  unusual paths and landings far from prediction), with your verdicts so far.
- **/anomalies/{event_id}/feedback**: your verdict on one event, e.g. `{"real": true, "note":
  "weather diversion"}`. Kept forever; marking again replaces it.
- **/anomalies/precision**: per kind and severity, how many events were raised, how many you
  reviewed, and the share you judged real (Phase 6's pass test).

Stop it with Ctrl+C.
