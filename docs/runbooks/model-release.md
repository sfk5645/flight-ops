# Releasing, rolling back and retraining models

Models live in MLflow on DagsHub (`predep-delay`, `inflight-landing`) with two aliases:
**champion** (used live) and **challenger** (a candidate). The status page shows both.

## A new in-flight version

The weekly `retrain-inflight` workflow (Mondays 22:30 UTC) trains one when no challenger is
waiting and 14+ new tracked days exist. If every gate passes, it becomes the challenger and
shadow mode starts: predict_live scores it next to the champion, and the daily job's shadow
check compares them on graded landings.

- **The run failed at "Run the gates"**: the new version didn't beat the champion or failed a
  common-sense test. Nothing changed live. The run's log shows which gate; it's recorded on the
  version as tags `gates` and `gates_failed`. Usually the next retrain (more data) is fine.
- **Failed earlier** (training set, training): a code or data problem; reproduce locally with
  the same command from the log.

## Shadow verdict (after 7 graded days)

The daily job tags the challenger `shadow=passed` or `shadow=failed` (detail in
`shadow_detail`; also on the status page).
- **Passed**: release it (below).
- **Failed**: nothing to do; it never served. The next retrain replaces it.

## Release

```bash
uv run --env-file .env python -m flightops.flows.release --model inflight-landing --version 4
```

Refused unless the version passed its gates (and, in-flight, shadow mode). Live scoring uses it
within 5 minutes. Pre-departure versions have no shadow mode: the gates on the newest BTS months
are their test (see `monthly-bts.md`).

## Roll back

```bash
uv run --env-file .env python -m flightops.flows.release --model inflight-landing --rollback
```

Restores the previous champion (once). Do it first, investigate after: worse live accuracy on
the status page right after a release, or predict_live failing since the release.
