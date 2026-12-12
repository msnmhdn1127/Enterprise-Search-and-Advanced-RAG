from __future__ import annotations

import asyncio
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import get_container, require_role
from app.core.container import Container
from app.core.rbac import Principal, Role
from app.ingestion.connectors import build_connector, load_connector_configs
from app.ingestion.connectors.runner import SyncReport, run_sync
from app.models.db import ConnectorState

router = APIRouter(prefix="/admin/connectors", tags=["connectors"])

_running: dict[str, asyncio.Task] = {}
_last: dict[str, SyncReport] = {}


@router.get("")
async def list_connectors(_: Principal = Depends(require_role(Role.admin)), c: Container = Depends(get_container)):
    cfgs = load_connector_configs(c.settings.connectors_file)
    out = []
    async with c.db.sessionmaker() as s:
        for name, cfg in cfgs.items():
            st = await s.get(ConnectorState, name)
            out.append(
                {
                    "name": name,
                    "type": cfg.get("type"),
                    "running": name in _running and not _running[name].done(),
                    "last_run_at": st.last_run_at if st else None,
                    "last_status": st.last_status if st else None,
                    "last_report": asdict(_last[name]) if name in _last else None,
                }
            )
    return out


@router.post("/{name}/sync", status_code=status.HTTP_202_ACCEPTED)
async def sync(
    name: str,
    full: bool = False,
    _: Principal = Depends(require_role(Role.admin)),
    c: Container = Depends(get_container),
):
    cfgs = load_connector_configs(c.settings.connectors_file)
    if name not in cfgs:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "connector not configured")
    if name in _running and not _running[name].done():
        raise HTTPException(status.HTTP_409_CONFLICT, "sync already running")
    connector = build_connector(name, cfgs[name])

    async def job():
        _last[name] = await run_sync(c, connector, full=full)

    _running[name] = asyncio.create_task(job())
    return {"name": name, "started": True, "full": full}
