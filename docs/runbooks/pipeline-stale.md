# The 5-minute pipeline is stale

The watchdog says OpenSky snapshots, in-flight predictions, unusual-flight flags or live
weather haven't been written for 20+ minutes.

## Find which step stopped

They run in this order inside the `opensky-snapshot` workflow, so the first stale one is the
cause:

1. **Snapshots stale** → the workflow isn't running, or OpenSky is failing.
2. **Snapshots fresh, predictions stale** → the predict step is failing.
3. **Predictions fresh, flags stale** → the anomaly rules are failing (logged, never fatal).
4. **Weather stale only** → aviationweather.gov is down or changed its file.

Open **Actions → opensky-snapshot** and look at the newest runs.

## No runs at all in the last 20+ minutes

The timer stopped. On cron-job.org, open the snapshot job's history:
- **401 or 403**: the GitHub token expired or was deleted. Make a new fine-grained token
  (`docs/setup.md`, Phase 3 step 1) and paste `Bearer <token>` into all four jobs' Authorization
  header (snapshot, daily, watchdog).
- **Job disabled**: cron-job.org disables jobs after many failures in a row. Fix the cause, then
  enable it again.
- **Calls succeed (204) but no runs appear**: GitHub Actions incident (githubstatus.com); wait.

## Runs exist but fail

Open the failed step's log:
- **Snapshot step, 401 from OpenSky**: OAuth client secret expired; renew it on opensky-network.org
  and update the `OPENSKY_CLIENT_SECRET` repo secret.
- **Snapshot step, 429 or timeouts**: daily credit limit or an OpenSky outage. Usually recovers by
  itself; nothing is lost except those snapshots.
- **Predict step**: a code or data error. Reproduce locally with
  `uv run --env-file .env python -m flightops.flows.predict_live`. If a new champion broke it,
  roll back (`model-release.md`).
- **DagsHub down**: predict_live falls back to the champion mirrored in R2 automatically; only a
  never-mirrored new champion can't load.

## After it recovers

Missed snapshots are gone (positions can't be fetched afterwards). Tracking joins short gaps
itself; a long outage just means fewer flights that day.
