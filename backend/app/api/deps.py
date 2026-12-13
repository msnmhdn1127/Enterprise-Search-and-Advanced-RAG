from __future__ import annotations

import json

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.container import Container
from app.core.rbac import Principal, Role
from app.core.security import decode_access_token
from app.models.db import User

bearer = HTTPBearer(
    auto_error=False,
    description="Paste the `access_token` value returned by POST /api/auth/token (without the word Bearer).",
)


def clean_token(raw: str) -> str:
    """Accept the token as people actually paste it into Swagger's Authorize box.

    Swagger already adds the ``Bearer`` scheme, so a pasted ``Bearer <jwt>``, a quoted ``"<jwt>"`` or the whole
    ``{"access_token": ...}`` response would otherwise be rejected as an invalid token.
    """
    token = raw.strip()
    if token.startswith("{"):
        try:
            token = str(json.loads(token).get("access_token", token))
        except (ValueError, AttributeError):
            pass
    token = token.strip().strip('"').strip("'").strip()
    while token[:7].lower() == "bearer ":
        token = token[7:].strip().strip('"').strip("'").strip()
    return token


def get_container(request: Request) -> Container:
    return request.app.state.container


def principal_from_user(user: User) -> Principal:
    return Principal(user_id=user.id, email=user.email, role=Role(user.role), groups=tuple(user.groups or []))


async def current_principal(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    c: Container = Depends(get_container),
) -> Principal:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token")
    try:
        claims = decode_access_token(clean_token(creds.credentials))
    except jwt.PyJWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or expired token") from None
    async with c.db.sessionmaker() as s:
        user = await s.get(User, claims.get("sub"))
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "user no longer exists")
    # Role and groups are read from the database on every request, so revocations apply immediately.
    return principal_from_user(user)


def require_role(role: Role):
    async def dep(p: Principal = Depends(current_principal)) -> Principal:
        if not p.has_role(role):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"requires role {role.value}")
        return p

    return dep
