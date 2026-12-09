"""Monthly refresh when BTS publishes a new month (~2 months late, e.g. September on Nov 19):
load it, rebuild the gold tables, retrain the pre-departure model and run its gates.

    uv run --env-file .env python -m flightops.flows.monthly_refresh --month 2026-09

Runs on the laptop, not GitHub Actions: building gold/training_set spills up to ~20 GB to
disk (dbt/profiles.yml), more than a free runner has. Each step is an existing command, run in
order; the first failure stops the rest. Every step is safe to re-run.

1. BTS month -> bronze/silver (flows/bts_history); the 24-month window then drops the oldest
2. airport weather for the month, if the archive has it (flows/weather_history)
3. dbt build: every gold table (training_set, delay_history_monthly, route_air_time_monthly,
   ...) and all data tests, including the point-in-time tests
4. train and register a new pre-departure version (flows/train_predep --register)
5. its gates; a version that passes becomes the challenger (flows/evaluate_model --promote)
6. delete data past its retention window (flows/prune_lake)

Live lookups (live/lookup.py) read the rebuilt history tables as soon as step 3 finishes, which
matters on its own: in month M the model expects BTS through M-3 (bts_lag_months), so a month
left unloaded is training/serving skew. Promotion stays deliberate: the pre-departure model
has no shadow mode (its predictions are made on request), so the gates on the newest BTS
months are its test; then `flows/release.py --model predep-delay --version N`.
"""

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

log = logging.getLogger(__name__)


def steps(month: str, train: bool) -> list[tuple[str, list[str]]]:
    python = [sys.executable, "-m"]
    dbt = [str(Path(sys.executable).with_name("dbt")), "build", "--project-dir", "dbt",
           "--profiles-dir", "dbt"]  # fmt: skip
    plan = [
        ("BTS month", [*python, "flightops.flows.bts_history", "--start", month, "--end", month]),
        (
            "airport weather",
            [*python, "flightops.flows.weather_history", "--start", month, "--end", month],
        ),
        ("gold tables and data tests", dbt),
    ]
    if train:
        plan += [
            ("train pre-departure model", [*python, "flightops.flows.train_predep", "--register"]),
            (
                "gates",
                [
                    *python,
                    "flightops.flows.evaluate_model",
                    "--model",
                    "predep-delay",
                    "--version",
                    "latest",
                    "--promote",
                ],
            ),  # fmt: skip
        ]
    plan.append(("retention", [*python, "flightops.flows.prune_lake"]))
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--month", required=True, help="the newly published BTS month, YYYY-MM")
    parser.add_argument(
        "--no-train", action="store_true", help="load and rebuild only (no new model version)"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name, command in steps(args.month, train=not args.no_train):
        started = time.monotonic()
        log.info("== %s: %s", name, " ".join(command[2:] if command[1] == "-m" else command))
        result = subprocess.run(command, check=False)
        if result.returncode != 0:
            log.error("%s failed (exit %d); stopping", name, result.returncode)
            sys.exit(result.returncode)
        log.info("== %s done in %.0f s", name, time.monotonic() - started)


if __name__ == "__main__":
    main()
