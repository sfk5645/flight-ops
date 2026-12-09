"""Daily drift check of the in-flight model's live inputs (monitoring/drift.py).

    uv run --env-file .env python -m flightops.flows.drift_check [--date 2026-12-09]

Compares the day's hourly live input samples with the training profile and writes one row
per input to gold/inflight_drift/date=D (kept 90 days), shown on the local /status page.
A step of the daily job; drift is a warning, not a failure, so nothing here fails the job
except a real error.
"""

import argparse
import logging
from datetime import UTC, date, datetime, timedelta

import pyarrow as pa

from flightops.monitoring import drift
from flightops.storage import LakeStorage

log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, help="UTC day (default: yesterday)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    day = args.date or datetime.now(UTC).date() - timedelta(days=1)

    lake = LakeStorage.from_settings()
    keys = lake.list_keys(drift.inputs_prefix(day))
    if not keys:
        log.warning("no live input samples for %s: nothing to compare", day)
        return
    current = lake.read_parquet_many(keys).to_pandas()
    ref = drift.reference(lake)
    result = drift.compare(ref.profile, current).assign(
        date=day, live_rows=len(current), reference_through=ref.newest_day
    )
    lake.write_parquet(drift.drift_key(day), pa.Table.from_pandas(result), overwrite=True)

    print(f"\n## Input drift {day}: {len(current)} live rows vs training (to {ref.newest_day})\n")
    print("| input | PSI | status | missing (training / live) |")
    print("|---|---|---|---|")
    for r in result.itertuples():
        print(f"| {r.feature} | {r.psi:.3f} | {r.status} |"
              f" {r.missing_reference:.1%} / {r.missing_live:.1%} |")  # fmt: skip


if __name__ == "__main__":
    main()
