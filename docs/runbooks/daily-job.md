# A daily output is missing

The watchdog checks, after 21:00 UTC, that yesterday's daily job wrote: tracked flights, graded
predictions, live accuracy scores, unusual-path flags and the input drift check.

## Check the run

**Actions → daily**, the run from ~20:00 UTC:
- **No run**: the cron-job.org daily job didn't fire; see the timer section of
  `pipeline-stale.md`.
- **Build yesterday's tracked flights failed**: everything after it is missing too. Raw snapshots
  are kept 3 days, so a rerun works for 2 more days.
- **A later step failed** (grading, path flags, drift, shadow check): those are allowed to fail
  without stopping the job, so the run shows green with a failed step inside. Open it.

## Rerun a day

**Actions → daily → Run workflow**, and enter the UTC day (`YYYY-MM-DD`). Every step overwrites
its own output, so a rerun is always safe. To rerun one step locally instead:

```bash
uv run --env-file .env python -m flightops.flows.compact_snapshots --date 2026-12-08
uv run --env-file .env python -m flightops.flows.grade_inflight --date 2026-12-08
uv run --env-file .env python -m flightops.flows.track_anomalies --date 2026-12-08
uv run --env-file .env python -m flightops.flows.drift_check --date 2026-12-08
```

Grading fails with "no live predictions" when predict_live didn't run that day; the day then
simply has no live score.
