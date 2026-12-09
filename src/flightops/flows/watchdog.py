"""Check that data is still flowing (monitoring/freshness.py); exit 1 if anything is stale.

    uv run --env-file .env python -m flightops.flows.watchdog

Run hourly by .github/workflows/watchdog.yml: a failed run makes GitHub email the owner. The
table goes to the run's summary page too, so the email's link shows what failed.
"""

import logging
import os
import sys
from datetime import UTC, datetime

from flightops.monitoring import freshness
from flightops.storage import LakeStorage


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    now = datetime.now(UTC)
    checks = freshness.evaluate(freshness.gather(LakeStorage.from_settings(), now))
    failed = [c for c in checks if not c.ok]
    lines = [
        f"## Watchdog {now:%Y-%m-%d %H:%M} UTC: "
        + (f"{len(failed)} problem(s)" if failed else "all fresh"),
        "",
        "| check | ok | detail |",
        "|---|---|---|",
        *(f"| {c.name} | {'✅' if c.ok else '❌'} | {c.detail} |" for c in checks),
    ]
    report = "\n".join(lines)
    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as out:
            out.write(report + "\n")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
