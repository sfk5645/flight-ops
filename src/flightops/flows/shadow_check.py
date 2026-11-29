"""Check whether the in-flight challenger has passed shadow mode (live/shadow.py).

    uv run --env-file .env python -m flightops.flows.shadow_check

Runs in the daily workflow after grading. Does nothing when no challenger is in shadow mode.
Records the result on the challenger version (tags shadow, shadow_detail) and prints it;
releasing a version that passed is a separate step (flows/release.py).
"""

import logging
import os
from datetime import UTC, datetime

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from flightops.flows.train_predep import markdown_frame  # noqa: E402
from flightops.live.champion import challenger_version  # noqa: E402
from flightops.live.shadow import SHADOW_DAYS, shadow_check  # noqa: E402
from flightops.models.registry import INFLIGHT  # noqa: E402
from flightops.storage import LakeStorage  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    version = challenger_version(INFLIGHT)
    if version is None:
        print(f"No {INFLIGHT} challenger in shadow mode.")
        return

    result = shadow_check(LakeStorage.from_settings(), datetime.now(UTC).date(), version)
    print(f"## Shadow mode: {INFLIGHT} v{version}\n")
    print(f"{len(result.days)} of {SHADOW_DAYS} days, {result.moments} shared moments\n")
    if result.status != "waiting":
        print(markdown_frame(result.table.round(3)), "\n")
        print("| check | result | detail |\n|---|---|---|")
        for gate in result.gates:
            print(f"| {gate.name} | {'PASS' if gate.passed else 'FAIL'} | {gate.detail} |")
    print(f"\nShadow mode: {result.status}")

    import mlflow

    client = mlflow.MlflowClient()
    client.set_model_version_tag(INFLIGHT, version, "shadow", result.status)
    detail = "; ".join(f"{g.name}: {g.detail}" for g in result.gates) or (
        f"{len(result.days)} of {SHADOW_DAYS} days so far"
    )
    client.set_model_version_tag(INFLIGHT, version, "shadow_detail", detail[:5000])


if __name__ == "__main__":
    main()
