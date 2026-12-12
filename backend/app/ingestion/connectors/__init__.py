"""Source connectors: Jira, Confluence, Slack, email (IMAP, mbox/eml) and SharePoint."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from app.ingestion.connectors.base import Connector, SyncBatch
from app.ingestion.connectors.confluence import ConfluenceConnector
from app.ingestion.connectors.email import ImapConnector, MboxConnector
from app.ingestion.connectors.jira import JiraConnector
from app.ingestion.connectors.sharepoint import SharePointConnector
from app.ingestion.connectors.slack import SlackConnector

REGISTRY: dict[str, type[Connector]] = {
    "jira": JiraConnector,
    "confluence": ConfluenceConnector,
    "slack": SlackConnector,
    "imap": ImapConnector,
    "mbox": MboxConnector,
    "sharepoint": SharePointConnector,
}

_ENV = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _expand(v: Any) -> Any:
    if isinstance(v, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1), ""), v)
    if isinstance(v, list):
        return [_expand(x) for x in v]
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    return v


def load_connector_configs(path: str | Path | None) -> dict[str, dict]:
    """``connectors.yaml``: ``{name: {type: jira, ...}}``. ``${VAR}`` is read from the environment, so
    secrets stay out of the file."""
    if not path or not Path(path).exists():
        return {}
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return {name: _expand(cfg) for name, cfg in raw.items()}


def build_connector(name: str, cfg: dict, client=None) -> Connector:
    kind = cfg.get("type")
    if kind not in REGISTRY:
        raise ValueError(f"connector {name!r}: unknown type {kind!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[kind](name, cfg, client)


__all__ = ["Connector", "SyncBatch", "REGISTRY", "build_connector", "load_connector_configs"]
