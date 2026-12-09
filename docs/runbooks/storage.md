# Storage over 8 GB

R2's free tier ends at 10 GB, and it's the only service with a card on file. The watchdog (and
`prune_lake` in the daily job) fails above 8 GB to leave room to act.

## Find what grew

```bash
uv run --env-file .env python -c "
from flightops.storage import LakeStorage
lake = LakeStorage.from_settings()
keys = lake.list_keys('')
tops = sorted({'/'.join(k.split('/')[:2]) for k in keys})
for t in tops: print(f'{lake.total_bytes(t + \"/\") / 1e9:6.2f} GB  {t}')
"
```

Normal is about 5 GB (Dec 2026). Usual causes:
- **Retention stopped**: the daily job's last step (`prune_lake`) failing; check the daily run.
  Run it by hand: `uv run --env-file .env python -m flightops.flows.prune_lake --dry-run`, then
  without `--dry-run`.
- **A new dataset without a retention rule**: add it to `DAILY_RULES` or `MONTHLY_RULES` in
  `src/flightops/retention.py`.
- **Raw snapshots piling up**: the R2 lifecycle rule (3 days on `bronze/opensky_states/`) was
  removed; re-add it in the Cloudflare dashboard (`docs/setup.md`).

Deleting data is permanent; prefer fixing retention and letting `prune_lake` do it.
