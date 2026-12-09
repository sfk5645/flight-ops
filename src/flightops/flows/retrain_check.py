"""Is it time to retrain the in-flight model? Used by .github/workflows/retrain-inflight.yml.

    uv run --env-file .env python -m flightops.flows.retrain_check

Yes when both hold:
- no challenger is waiting for its shadow verdict (a new one would replace it before it is
  judged; a challenger that failed shadow mode doesn't block);
- tracking has RETRAIN_AFTER_DAYS more days than the champion was tested on (its `test_to`
  param), so the new model sees enough newer flights to be worth a 7-day shadow run.

Prints the reason and, on GitHub Actions, writes `retrain=true|false` to $GITHUB_OUTPUT. Never
trains or changes anything itself.
"""

import logging
import os
from dataclasses import dataclass
from datetime import date

from flightops.models.registry import INFLIGHT
from flightops.storage import LakeStorage

RETRAIN_AFTER_DAYS = 14


@dataclass(frozen=True)
class Decision:
    retrain: bool
    reason: str


def decide(
    champion: str, challenger: str | None, shadow_result: str | None, tested_to: date,
    newest_day: date,
) -> Decision:  # fmt: skip
    if challenger and challenger != champion and shadow_result != "failed":
        return Decision(False, f"challenger v{challenger} is in shadow mode ({shadow_result})")
    new_days = (newest_day - tested_to).days
    if new_days < RETRAIN_AFTER_DAYS:
        return Decision(
            False,
            f"only {new_days} tracked days after champion v{champion}'s test days (needs "
            f"{RETRAIN_AFTER_DAYS})",
        )
    return Decision(True, f"{new_days} new tracked days since champion v{champion}'s test days")


def newest_tracked_day(lake: LakeStorage) -> date:
    days = {k.split("date=")[1][:10] for k in lake.list_keys("silver/tracked_flights/")}
    return date.fromisoformat(max(days))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient()
    champion = client.get_model_version_by_alias(INFLIGHT, "champion")
    try:
        challenger = client.get_model_version_by_alias(INFLIGHT, "challenger")
        challenger_version, shadow = challenger.version, challenger.tags.get("shadow", "waiting")
    except MlflowException:
        challenger_version, shadow = None, None
    run = client.get_run(champion.run_id or "")
    decision = decide(
        champion.version,
        challenger_version,
        shadow,
        date.fromisoformat(run.data.params["test_to"]),
        newest_tracked_day(LakeStorage.from_settings()),
    )
    print(f"retrain: {decision.retrain} ({decision.reason})")
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a") as out:
            out.write(f"retrain={'true' if decision.retrain else 'false'}\n")


if __name__ == "__main__":
    main()
