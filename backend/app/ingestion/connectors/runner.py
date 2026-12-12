"""Runs a connector sync through the ingestion pipeline and persists its cursor."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import select

from app.ingestion.connectors.base import Connector
from app.models.db import ConnectorState, Document

log = logging.getLogger(__name__)


@dataclass
class SyncReport:
    connector: str
    created: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)
    status: str = "ok"


async def run_sync(container, connector: Connector, full: bool = False) -> SyncReport:
    report = SyncReport(connector.name)
    async with container.db.sessionmaker() as s:
        state = await s.get(ConnectorState, connector.name)
        cursor = {} if (state is None or full) else dict(state.cursor or {})

    async def save(cur: dict | None, status: str):
        async with container.db.sessionmaker() as s:
            st = await s.get(ConnectorState, connector.name)
            if st is None:
                st = ConnectorState(name=connector.name, source=connector.source)
                s.add(st)
            if cur is not None:
                st.cursor = cur
            st.last_run_at = datetime.now(UTC)
            st.last_status = status[:255]
            await s.commit()

    try:
        async for batch in connector.sync(cursor):
            for doc in batch.documents:
                try:
                    r = await container.ingest(doc)
                    key = r.status if r.status in ("created", "updated") else "unchanged"
                    setattr(report, key, getattr(report, key) + 1)
                except Exception as e:  # one bad document must not stop the sync
                    report.failed += 1
                    report.errors.append(f"{doc.source_id}: {e}"[:300])
                    log.exception("ingest failed for %s/%s", doc.source, doc.source_id)
            for sid in batch.deleted_source_ids:
                async with container.db.sessionmaker() as s:
                    row = (
                        await s.execute(
                            select(Document).where(Document.source == connector.source, Document.source_id == sid)
                        )
                    ).scalar_one_or_none()
                if row is not None and await container.delete_document(row.id):
                    report.deleted += 1
            if batch.cursor is not None:
                await save(batch.cursor, "running")
        report.status = "ok" if not report.failed else f"ok with {report.failed} failed documents"
    except Exception as e:
        report.status = f"error: {e}"
        log.exception("connector %s failed", connector.name)
    finally:
        await connector.close()
    await save(None, report.status)
    return report
