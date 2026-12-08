from __future__ import annotations

import hashlib
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import select

from app.api.deps import current_principal, get_container, require_role
from app.core.container import Container
from app.core.rbac import Principal, Role, can_read, normalize_acl
from app.ingestion.parsers import MIME_BY_EXT, UnsupportedFormat, parse_file
from app.models.db import Document
from app.models.domain import SourceDocument
from app.models.schemas import DocumentOut, IngestOut, TextDocumentIn

router = APIRouter(prefix="/documents", tags=["documents"])


def check_acl_assignment(p: Principal, acl: list[str]) -> list[str]:
    """Editors may share with the public, themselves and groups they belong to; admins with anyone."""
    acl = normalize_acl(acl)
    if p.role == Role.admin:
        return acl
    allowed = set(p.acl_principals)
    bad = [a for a in acl if a not in allowed]
    if bad:
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"you cannot grant access to {bad}")
    return acl


def _split(v: str | None) -> list[str]:
    return [x.strip() for x in (v or "").split(",") if x.strip()]


def _out(d: Document) -> DocumentOut:
    return DocumentOut(
        id=d.id,
        source=d.source,
        source_id=d.source_id,
        title=d.title,
        uri=d.uri,
        acl=d.acl,
        chunk_count=d.chunk_count,
        created_at=d.created_at,
        updated_at=d.updated_at,
    )


@router.post("/upload", response_model=IngestOut, status_code=201)
async def upload(
    file: UploadFile = File(...),
    acl: str | None = Form(None, description="comma-separated, e.g. group:engineering,user:42; empty = public"),
    tags: str | None = Form(None),
    title: str | None = Form(None),
    p: Principal = Depends(require_role(Role.editor)),
    c: Container = Depends(get_container),
):
    data = await file.read()
    if len(data) > c.settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "file too large")
    name = file.filename or "upload"
    try:
        parsed = parse_file(name, data)
    except UnsupportedFormat as e:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(e)) from None
    if not parsed.text.strip():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "no extractable text (scanned PDF?)")
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    doc = SourceDocument(
        source="upload",
        source_id=f"{p.user_id}:{hashlib.sha256(name.encode()).hexdigest()[:16]}",
        title=title or parsed.title or name,
        text=parsed.text,
        mime_type=MIME_BY_EXT.get(ext),
        acl=check_acl_assignment(p, _split(acl)),
        author=parsed.metadata.get("author") or p.email,
        created_at=datetime.now(UTC),
        tags=_split(tags),
        metadata={"filename": name, "uploaded_by": p.email},
        sections=parsed.sections,
    )
    r = await c.ingest(doc)
    return IngestOut(document_id=r.document_id, title=r.title, chunks=r.chunks, status=r.status)


@router.post("/text", response_model=IngestOut, status_code=201)
async def ingest_text(
    body: TextDocumentIn,
    p: Principal = Depends(require_role(Role.editor)),
    c: Container = Depends(get_container),
):
    doc = SourceDocument(
        source="upload",
        source_id=body.source_id or f"{p.user_id}:{hashlib.sha256(body.title.encode()).hexdigest()[:16]}",
        title=body.title,
        text=body.text,
        uri=body.uri,
        acl=check_acl_assignment(p, body.acl),
        author=body.author or p.email,
        created_at=body.created_at or datetime.now(UTC),
        tags=body.tags,
    )
    r = await c.ingest(doc)
    return IngestOut(document_id=r.document_id, title=r.title, chunks=r.chunks, status=r.status)


@router.get("", response_model=list[DocumentOut])
async def list_documents(
    source: str | None = None,
    limit: int = 100,
    offset: int = 0,
    p: Principal = Depends(current_principal),
    c: Container = Depends(get_container),
):
    async with c.db.sessionmaker() as s:
        q = select(Document).order_by(Document.updated_at.desc())
        if source:
            q = q.where(Document.source == source)
        rows = (await s.execute(q)).scalars().all()
    visible = [d for d in rows if can_read(p, d.acl)]
    return [_out(d) for d in visible[offset : offset + min(limit, 500)]]


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(
    document_id: str, p: Principal = Depends(current_principal), c: Container = Depends(get_container)
):
    async with c.db.sessionmaker() as s:
        d = await s.get(Document, document_id)
    if d is None or not can_read(p, d.acl):  # same 404 for both, so existence does not leak
        raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
    return _out(d)


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: str, p: Principal = Depends(require_role(Role.editor)), c: Container = Depends(get_container)
):
    async with c.db.sessionmaker() as s:
        d = await s.get(Document, document_id)
    if d is None or not can_read(p, d.acl):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
    await c.delete_document(document_id)
