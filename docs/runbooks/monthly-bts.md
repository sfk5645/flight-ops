# BTS published a new month

BTS publishes each month about 7 weeks after it ends (September 2026 on Nov 19). Check with:

```bash
curl -sI https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2026_10.zip | head -1
```

(`200` = out, `404` = not yet.) Then, on the laptop (needs ~20 GB free disk; about an hour):

```bash
uv run --env-file .env python -m flightops.flows.monthly_refresh --month 2026-10
```

It loads the month, rebuilds every gold table with its data tests, trains a pre-departure
version and runs its gates (a pass makes it the challenger), then prunes old months.

**Why it matters even without a new model:** in month M the pre-departure model expects BTS
history through M-3. A month left unloaded means live lookups use older history than training
did (skew).

**After it:** if the gates passed and the scores are better (the log prints both), release it
(`model-release.md`). If dbt tests fail, nothing after them ran; the failing test's SQL is in
`dbt/tests/` or `dbt/models/*/_*.yml`.
