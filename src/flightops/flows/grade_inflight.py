"""Score a day of live in-flight predictions against detected landings (live/grading.py).

    uv run --env-file .env python -m flightops.flows.grade_inflight               # yesterday
    uv run --env-file .env python -m flightops.flows.grade_inflight --date 2026-11-30

Runs in the daily workflow right after that day's tracked flights are built. Safe to re-run.
"""

import argparse
import logging
from datetime import UTC, date, datetime, timedelta

from flightops.live.grading import grade_day
from flightops.storage import LakeStorage

log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, help="UTC day (default: yesterday)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    day = args.date or datetime.now(UTC).date() - timedelta(days=1)

    scores, outcomes = grade_day(LakeStorage.from_settings(), day)
    for role, counts in outcomes.items():
        part = scores[scores["role"] == role]
        total = int(counts.sum())
        print(f"\n## Live in-flight scores, {day}: {role} v{part['model_version'].iloc[0]}\n")
        print(", ".join(f"{name} {n} ({n / total:.1%})" for name, n in counts.items()), "\n")
        print(
            "| slice | moments | P50 error (min) | within 5 min | in P10-P90 | range width"
            " | pinball |"
        )
        print("|---|---|---|---|---|---|---|")
        for row in part.itertuples():
            name = "all" if row.slice == "all" else f"{row.slice} {row.value}"
            print(
                f"| {name} | {row.moments} | {row.mae:.2f} | {row.within_5:.1%}"
                f" | {row.coverage:.1%} | {row.width:.1f} | {row.pinball:.3f} |"
            )


if __name__ == "__main__":
    main()
