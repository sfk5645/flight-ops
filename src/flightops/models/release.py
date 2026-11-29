"""Make a model version the champion, or undo the last change.

Which version is live is just the `champion` alias in the registry: predict_live asks for it
every run, so moving the alias releases a model within 5 minutes, and moving it back rolls it
back. These functions are the only place that moves it after the first champion.

promote() refuses a version that hasn't earned it:
- every model: the promotion gates passed (tag gates = passed, set by flows/evaluate_model.py);
- in-flight: shadow mode passed too (tag shadow = passed, set by flows/shadow_check.py), since
  its live accuracy can be measured before release. Pre-departure predictions are made only on
  request, so its gates (scored on the newest BTS months) are its check.

The champion it replaces is kept as the registered model's `previous_champion` tag, so
rollback() is one step. A rolled-back version is tagged rolled_back = true.
"""

from typing import Any

from flightops.models.registry import INFLIGHT

PREVIOUS = "previous_champion"


class ReleaseRefusedError(Exception):
    """The version hasn't passed what a release needs."""


def _alias(client: Any, name: str, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except Exception:
        return None


def checks_for(name: str) -> list[str]:
    return ["gates", "shadow"] if name == INFLIGHT else ["gates"]


def promote(client: Any, name: str, version: str) -> str | None:
    """Make `version` the champion. Returns the version it replaced (None if there was none)."""
    tags = client.get_model_version(name, version).tags
    missing = [check for check in checks_for(name) if tags.get(check) != "passed"]
    if missing:
        found = ", ".join(f"{check}={tags.get(check, 'not run')}" for check in missing)
        raise ReleaseRefusedError(f"{name} v{version} can't be released: {found}")

    current = _alias(client, name, "champion")
    if current == version:
        raise ReleaseRefusedError(f"{name} v{version} is already the champion")
    client.set_registered_model_alias(name, "champion", version)
    if current:
        client.set_registered_model_tag(name, PREVIOUS, current)
    # a challenger that was in shadow mode now equals the champion: shadow mode ends by itself
    return current


def rollback(client: Any, name: str) -> tuple[str, str]:
    """Put the previous champion back. Returns (rolled back version, restored version)."""
    previous = client.get_registered_model(name).tags.get(PREVIOUS)
    current = _alias(client, name, "champion")
    if not previous or not current:
        raise ReleaseRefusedError(f"{name} has no previous champion to go back to")
    client.set_registered_model_alias(name, "champion", previous)
    client.set_registered_model_alias(name, "challenger", previous)
    client.set_model_version_tag(name, current, "rolled_back", "true")
    # one step back only: rolling back again must not bring the bad version back
    client.delete_registered_model_tag(name, PREVIOUS)
    return current, previous
