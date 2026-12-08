from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.api.deps import current_principal, get_container
from app.core.container import Container
from app.core.rbac import Principal
from app.core.telemetry import start_trace
from app.models.schemas import ChatIn, ConversationOut, MessageOut, SearchHitOut, SearchIn, SearchOut

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchOut)
async def search(body: SearchIn, p: Principal = Depends(current_principal), c: Container = Depends(get_container)):
    trace = start_trace()
    r = await c.search.search(
        body.query,
        p.acl_principals,
        body.filters,
        top_k=body.top_k,
        retriever=body.retriever,
        rewrite=body.rewrite,
    )
    return SearchOut(
        query=body.query,
        rewritten_query=r.query.standalone,
        variants=r.query.variants,
        hits=[
            SearchHitOut(
                chunk_id=h.chunk.id,
                document_id=h.chunk.document_id,
                title=h.chunk.title,
                source=h.chunk.source,
                uri=h.chunk.uri,
                section=h.chunk.section,
                text=h.chunk.text,
                score=h.score,
                ranks=h.ranks,
            )
            for h in r.hits
        ],
        timings_ms={k: round(v, 2) for k, v in trace.stages.items()},
    )


@router.post("/chat")
async def chat(body: ChatIn, p: Principal = Depends(current_principal), c: Container = Depends(get_container)):
    try:
        events = c.chat.ask(p, body.question, body.conversation_id, body.filters, body.use_cache)
        first = await anext(events)
    except PermissionError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "conversation not found") from None

    if not body.stream:
        last = first
        async for ev in events:
            if ev["type"] == "error":
                raise HTTPException(status.HTTP_502_BAD_GATEWAY, ev["message"])
            last = ev
        return last

    async def sse():
        yield f"event: {first['type']}\ndata: {json.dumps(first)}\n\n"
        async for ev in events:
            yield f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n"

    return StreamingResponse(
        sse(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/conversations", response_model=list[ConversationOut])
async def conversations(p: Principal = Depends(current_principal), c: Container = Depends(get_container)):
    return [
        ConversationOut(id=x.id, title=x.title, created_at=x.created_at)
        for x in await c.conversations.list_for_user(p.user_id)
    ]


@router.get("/conversations/{conversation_id}", response_model=list[MessageOut])
async def conversation_messages(
    conversation_id: str, p: Principal = Depends(current_principal), c: Container = Depends(get_container)
):
    try:
        msgs = await c.conversations.messages(p.user_id, conversation_id)
    except PermissionError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "conversation not found") from None
    return [
        MessageOut(id=m.id, role=m.role, content=m.content, citations=m.citations, created_at=m.created_at)
        for m in msgs
    ]


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: str, p: Principal = Depends(current_principal), c: Container = Depends(get_container)
):
    if not await c.conversations.delete(p.user_id, conversation_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "conversation not found")
