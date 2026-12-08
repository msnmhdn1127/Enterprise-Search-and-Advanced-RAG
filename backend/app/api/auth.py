from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select

from app.api.deps import current_principal, get_container, require_role
from app.core.container import Container
from app.core.rbac import Principal, Role
from app.core.security import create_access_token, hash_password, verify_password
from app.models.db import User
from app.models.schemas import RegisterIn, TokenIn, TokenOut, UserOut, UserUpdate

router = APIRouter(tags=["auth"])


def _out(u: User) -> UserOut:
    return UserOut(id=u.id, email=u.email, role=u.role, groups=list(u.groups or []))


@router.post("/auth/register", response_model=UserOut, status_code=201)
async def register(body: RegisterIn, c: Container = Depends(get_container)):
    async with c.db.sessionmaker() as s:
        count = (await s.execute(select(func.count()).select_from(User))).scalar_one()
        if count > 0 and not c.settings.allow_self_registration:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "self-registration is disabled")
        if (await s.execute(select(User).where(User.email == body.email.lower()))).scalar_one_or_none():
            raise HTTPException(status.HTTP_409_CONFLICT, "email already registered")
        # The first account bootstraps the system as admin; everyone after starts as viewer.
        user = User(
            email=body.email.lower(),
            password_hash=hash_password(body.password),
            role=Role.admin.value if count == 0 else Role.viewer.value,
            groups=[],
        )
        s.add(user)
        await s.commit()
        return _out(user)


@router.post("/auth/token", response_model=TokenOut)
async def token(body: TokenIn, c: Container = Depends(get_container)):
    async with c.db.sessionmaker() as s:
        user = (await s.execute(select(User).where(User.email == body.email.lower()))).scalar_one_or_none()
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid email or password")
    return TokenOut(access_token=create_access_token(user.id))


@router.get("/auth/me", response_model=UserOut)
async def me(p: Principal = Depends(current_principal)):
    return UserOut(id=p.user_id, email=p.email, role=p.role.value, groups=list(p.groups))


@router.get("/admin/users", response_model=list[UserOut])
async def list_users(_: Principal = Depends(require_role(Role.admin)), c: Container = Depends(get_container)):
    async with c.db.sessionmaker() as s:
        return [_out(u) for u in (await s.execute(select(User).order_by(User.email))).scalars()]


@router.patch("/admin/users/{user_id}", response_model=UserOut)
async def update_user(
    user_id: str,
    body: UserUpdate,
    admin: Principal = Depends(require_role(Role.admin)),
    c: Container = Depends(get_container),
):
    async with c.db.sessionmaker() as s:
        user = await s.get(User, user_id)
        if user is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "user not found")
        if body.role is not None:
            if user.id == admin.user_id and body.role != Role.admin.value:
                raise HTTPException(status.HTTP_400_BAD_REQUEST, "admins cannot demote themselves")
            user.role = body.role
        if body.groups is not None:
            user.groups = sorted({g.strip() for g in body.groups if g.strip()})
        await s.commit()
        return _out(user)
