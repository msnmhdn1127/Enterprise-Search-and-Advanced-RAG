"""Conversation history persisted in the metadata database."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.models.db import Conversation, Message


class ConversationStore:
    def __init__(self, sessionmaker: async_sessionmaker):
        self.sessionmaker = sessionmaker

    async def get_or_create(self, user_id: str, conversation_id: str | None, first_question: str) -> Conversation:
        async with self.sessionmaker() as s:
            if conversation_id:
                conv = await s.get(Conversation, conversation_id)
                if conv is None or conv.user_id != user_id:
                    raise PermissionError("conversation not found")
                return conv
            conv = Conversation(user_id=user_id, title=first_question.strip()[:120] or "New conversation")
            s.add(conv)
            await s.commit()
            return conv

    async def history(self, conversation_id: str, turns: int) -> list[dict]:
        async with self.sessionmaker() as s:
            rows = (
                (
                    await s.execute(
                        select(Message)
                        .where(Message.conversation_id == conversation_id)
                        .order_by(Message.created_at.desc())
                        .limit(turns * 2)
                    )
                )
                .scalars()
                .all()
            )
        return [{"role": m.role, "content": m.content} for m in reversed(rows)]

    async def append(self, conversation_id: str, role: str, content: str, citations: list[dict] | None = None):
        async with self.sessionmaker() as s:
            s.add(Message(conversation_id=conversation_id, role=role, content=content, citations=citations or []))
            await s.commit()

    async def list_for_user(self, user_id: str) -> list[Conversation]:
        async with self.sessionmaker() as s:
            return list(
                (
                    await s.execute(
                        select(Conversation)
                        .where(Conversation.user_id == user_id)
                        .order_by(Conversation.created_at.desc())
                    )
                ).scalars()
            )

    async def messages(self, user_id: str, conversation_id: str) -> list[Message]:
        async with self.sessionmaker() as s:
            conv = await s.get(Conversation, conversation_id)
            if conv is None or conv.user_id != user_id:
                raise PermissionError("conversation not found")
            return list(
                (
                    await s.execute(
                        select(Message).where(Message.conversation_id == conversation_id).order_by(Message.created_at)
                    )
                ).scalars()
            )

    async def delete(self, user_id: str, conversation_id: str) -> bool:
        async with self.sessionmaker() as s:
            conv = await s.get(Conversation, conversation_id)
            if conv is None or conv.user_id != user_id:
                return False
            await s.delete(conv)
            await s.commit()
            return True
