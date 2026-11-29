"""Release a model version (make it the champion) or roll back to the previous one.

    uv run --env-file .env python -m flightops.flows.release --model inflight-landing --version 4
    uv run --env-file .env python -m flightops.flows.release --model inflight-landing --rollback

Live scoring picks up the change on its next run (within 5 minutes). Releasing refuses a
version that hasn't passed its gates (and, for in-flight, shadow mode); see models/release.py.
"""

import argparse
import os
import sys

from flightops.models.registry import INFLIGHT, PREDEP
from flightops.models.release import ReleaseRefusedError, promote, rollback

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, choices=[INFLIGHT, PREDEP])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--version", help="version to make the champion")
    action.add_argument("--rollback", action="store_true", help="go back to the previous champion")
    args = parser.parse_args()

    import mlflow

    client = mlflow.MlflowClient()
    try:
        if args.rollback:
            bad, restored = rollback(client, args.model)
            print(f"{args.model}: v{bad} rolled back; v{restored} is the champion again.")
        else:
            replaced = promote(client, args.model, args.version)
            was = f" (was v{replaced})" if replaced else ""
            print(f"{args.model}: v{args.version} is now the champion{was}.")
    except ReleaseRefusedError as refused:
        sys.exit(str(refused))


if __name__ == "__main__":
    main()
