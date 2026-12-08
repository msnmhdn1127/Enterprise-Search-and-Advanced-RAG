"""Role-based access control and document-level ACLs.

Two layers:

* **Roles** gate API operations: ``viewer`` can search and chat, ``editor`` can also ingest,
  ``admin`` can also manage users, connectors and evaluations.
* **ACL principals** gate documents. Every chunk carries an ``acl`` list such as
  ``["group:engineering", "user:42", "email:dana@corp.com"]`` or ``["public"]``. Connectors usually know
  people by email, so ``email:`` principals let source-system permissions map onto platform users.
  A user may read a chunk when the chunk's
  ACL shares at least one principal with the user's principal set. The filter is pushed *into*
  the vector and keyword queries, so unauthorized chunks are never retrieved, ranked, cached or cited.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

PUBLIC = "public"


class Role(StrEnum):
    viewer = "viewer"
    editor = "editor"
    admin = "admin"


_ROLE_RANK = {Role.viewer: 0, Role.editor: 1, Role.admin: 2}


@dataclass(frozen=True)
class Principal:
    """The authenticated caller, reduced to what access decisions need."""

    user_id: str
    email: str
    role: Role = Role.viewer
    groups: tuple[str, ...] = field(default_factory=tuple)

    def has_role(self, required: Role) -> bool:
        return _ROLE_RANK[self.role] >= _ROLE_RANK[required]

    @property
    def acl_principals(self) -> list[str]:
        """Principals this user matches in a document ACL. Sorted, so it is stable as a cache key."""
        return sorted(
            {PUBLIC, f"user:{self.user_id}", f"email:{self.email.lower()}", *(f"group:{g}" for g in self.groups)}
        )

    @property
    def scope_key(self) -> str:
        return "|".join(self.acl_principals)


def normalize_acl(acl: list[str] | None) -> list[str]:
    """Clean an ACL from a connector or upload. An empty ACL means public."""
    if not acl:
        return [PUBLIC]
    out = set()
    for entry in acl:
        entry = entry.strip()
        if not entry:
            continue
        if entry == PUBLIC or entry.startswith(("user:", "group:")):
            out.add(entry)
        elif entry.startswith("email:"):
            out.add(entry.lower())
        else:
            out.add(f"group:{entry}")
    return sorted(out) or [PUBLIC]


def can_read(principal: Principal, acl: list[str]) -> bool:
    return bool(set(principal.acl_principals) & set(acl))
