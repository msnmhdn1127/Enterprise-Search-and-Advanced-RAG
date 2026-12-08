from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, EmailStr, Field

from app.models.domain import MetadataFilter


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=256)


class TokenIn(BaseModel):
    email: EmailStr
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserOut(BaseModel):
    id: str
    email: str
    role: str
    groups: list[str]


class UserUpdate(BaseModel):
    role: Literal["viewer", "editor", "admin"] | None = None
    groups: list[str] | None = None


class TextDocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=1024)
    text: str = Field(min_length=1)
    source_id: str | None = None
    uri: str | None = None
    acl: list[str] = Field(default_factory=list, description='e.g. ["group:engineering"]; empty = public')
    tags: list[str] = Field(default_factory=list)
    author: str | None = None
    created_at: datetime | None = None


class DocumentOut(BaseModel):
    id: str
    source: str
    source_id: str
    title: str
    uri: str | None
    acl: list[str]
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class IngestOut(BaseModel):
    document_id: str
    title: str
    chunks: int
    status: str


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    filters: MetadataFilter | None = None
    top_k: int | None = Field(default=None, ge=1, le=100)
    retriever: Literal["dense", "keyword", "hybrid"] | None = None
    rewrite: bool = False


class SearchHitOut(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    source: str
    uri: str | None
    section: str | None
    text: str
    score: float
    ranks: dict[str, int]


class SearchOut(BaseModel):
    query: str
    rewritten_query: str
    variants: list[str]
    hits: list[SearchHitOut]
    timings_ms: dict[str, float]


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    filters: MetadataFilter | None = None
    stream: bool = True
    use_cache: bool = True


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: datetime


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    citations: list[dict]
    created_at: datetime
