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

RUNBOOKS = "https://github.com/sfk5645/flight-ops/blob/main/docs/runbooks/"
DAILY_CHECKS = {"tracked flights", "graded predictions", "live accuracy scores",
                "unusual-path flags", "input drift"}  # fmt: skip


def runbook(check: str) -> str:
    page = ("storage.md" if check == "storage" else "daily-job.md" if check in DAILY_CHECKS
            else "pipeline-stale.md")  # fmt: skip
    return f"[{page}]({RUNBOOKS}{page})"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    now = datetime.now(UTC)
    checks = freshness.evaluate(freshness.gather(LakeStorage.from_settings(), now))
    failed = [c for c in checks if not c.ok]
    lines = [
        f"## Watchdog {now:%Y-%m-%d %H:%M} UTC: "
        + (f"{len(failed)} problem(s)" if failed else "all fresh"),
        "",
        "| check | ok | detail | if it fails |",
        "|---|---|---|---|",
        *(
            f"| {c.name} | {'✅' if c.ok else '❌'} | {c.detail} | {runbook(c.name)} |"
            for c in checks
        ),  # fmt: skip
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
