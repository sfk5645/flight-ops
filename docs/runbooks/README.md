# Runbooks

What to do when something breaks. Every watchdog failure links to one of these.

| Symptom | Runbook |
|---|---|
| Watchdog: snapshots, predictions, flags or live weather stale | [pipeline-stale.md](pipeline-stale.md) |
| Watchdog: a daily output missing (tracked flights, graded predictions, scores, path flags, drift) | [daily-job.md](daily-job.md) |
| Watchdog: storage over 8 GB | [storage.md](storage.md) |
| `retrain-inflight` run failed, shadow verdict, releasing or rolling back a model | [model-release.md](model-release.md) |
| BTS published a new month | [monthly-bts.md](monthly-bts.md) |
| Status page: inputs drifted | [drift.md](drift.md) |

The status page (`uv run --env-file .env uvicorn flightops.api:app --port 8000`, then
http://localhost:8000/status) shows every check at once. Workflows are started from the repo's
**Actions** tab (**Run workflow**).
