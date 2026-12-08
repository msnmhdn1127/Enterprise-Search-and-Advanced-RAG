from __future__ import annotations

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.container import Container
from app.core.rbac import Principal, Role
from app.core.security import decode_access_token
from app.models.db import User

bearer = HTTPBearer(auto_error=False)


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
        claims = decode_access_token(creds.credentials)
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
