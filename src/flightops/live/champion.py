"""Load the model versions used live: the `champion` (shown) and, in shadow mode, the
`challenger` (scored and graded, never shown).

The registry (MLflow on DagsHub) decides which version is live; moving the alias is how a new
model is released or rolled back. The model itself is ~45 MB, and downloading it from DagsHub
every 5 minutes would be ~13 GB a day from a free service, so each version is copied once into
R2 (models/<name>/v<version>.tar.gz, ~15 MB) and runs read that copy. Only the alias lookup, one
small request, goes to DagsHub each run.

If DagsHub can't be reached, the run uses the version it last served (models/<name>/serving)
rather than stopping: a slightly stale model beats no predictions.
"""

import io
import logging
import os
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from flightops.storage import LakeStorage

log = logging.getLogger(__name__)

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

ALIAS = "champion"


def archive_key(name: str, version: str) -> str:
    return f"models/{name}/v{version}.tar.gz"


def serving_key(name: str) -> str:
    return f"models/{name}/serving"


def champion_version(lake: LakeStorage, name: str) -> str:
    """The version the alias points at; the last served one if the registry can't be asked."""
    from mlflow import MlflowClient

    try:
        return str(MlflowClient().get_model_version_by_alias(name, ALIAS).version)
    except Exception:
        if not lake.exists(serving_key(name)):
            raise
        version = lake.read_bytes(serving_key(name)).decode()
        log.warning("model registry unreachable; using last served %s v%s", name, version)
        return version


def _mirror(lake: LakeStorage, name: str, version: str) -> None:
    """Copy a registered version's files from the registry into R2."""
    import mlflow

    with tempfile.TemporaryDirectory() as tmp:
        path = mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{name}/{version}", dst_path=tmp
        )
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            archive.add(path, arcname="model")
        lake.write_bytes(archive_key(name, version), buffer.getvalue())
    log.info("copied %s v%s to R2 (%.1f MB)", name, version, buffer.tell() / 1e6)


def challenger_version(name: str) -> str | None:
    """The `challenger` version when it differs from the champion (it is in shadow mode), else
    None. Also None when the registry can't be reached: shadow predictions are optional."""
    from mlflow import MlflowClient

    try:
        client = MlflowClient()
        challenger = str(client.get_model_version_by_alias(name, "challenger").version)
        champion = str(client.get_model_version_by_alias(name, ALIAS).version)
    except Exception:
        return None
    return None if challenger == champion else challenger


def load_version(lake: LakeStorage, name: str, version: str) -> Any:
    """A registered version as a pyfunc model, from its R2 copy (made on first use)."""
    import mlflow

    if not lake.exists(archive_key(name, version)):
        _mirror(lake, name, version)
    with tempfile.TemporaryDirectory() as tmp:
        data = lake.read_bytes(archive_key(name, version))
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            archive.extractall(tmp, filter="data")
        return mlflow.pyfunc.load_model(str(Path(tmp, "model")))


def load_champion(lake: LakeStorage, name: str) -> tuple[Any, str]:
    """(loaded pyfunc model, version)."""
    version = champion_version(lake, name)
    model = load_version(lake, name, version)
    key = serving_key(name)
    if not lake.exists(key) or lake.read_bytes(key).decode() != version:
        lake.write_bytes(key, version.encode())
        log.info("now serving %s v%s", name, version)
    return model, version
