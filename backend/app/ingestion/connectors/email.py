"""Email connectors.

``imap``: incremental sync of IMAP folders by UID (UIDVALIDITY-checked). Config:
    host, port (993), username, password (an app password), folders: [INBOX], mailbox_owner: dana@corp.com
``mbox``: one-off import of a local .mbox file or a directory of .eml files. Config: path, mailbox_owner

Access: a message is readable by the mailbox owner and by the addresses on From, To and Cc, as
``email:`` principals. Set ``acl`` in the config to override, for example for a shared mailbox.
"""

from __future__ import annotations

import asyncio
import email
import email.policy
import email.utils
import imaplib
import mailbox
from pathlib import Path

from app.ingestion.connectors.base import Connector, SyncBatch
from app.ingestion.parsers import parse_email
from app.models.domain import SourceDocument


def message_to_document(
    raw: bytes, source: str, source_id: str, owner: str | None, acl_override: list[str] | None
) -> SourceDocument:
    msg = email.message_from_bytes(raw, policy=email.policy.default)
    parsed = parse_email(raw)
    if acl_override:
        acl = list(acl_override)
    else:
        addrs = {
            a.lower() for _, a in email.utils.getaddresses([str(msg.get(h, "")) for h in ("from", "to", "cc")]) if a
        }
        if owner:
            addrs.add(owner.lower())
        acl = sorted(f"email:{a}" for a in addrs) or ["group:email-unknown"]
    try:
        created = email.utils.parsedate_to_datetime(str(msg["date"])) if msg["date"] else None
    except (TypeError, ValueError):
        created = None
    return SourceDocument(
        source=source,
        source_id=str(msg.get("message-id") or source_id).strip("<>"),
        title=parsed.title or "(no subject)",
        text=parsed.text,
        acl=acl,
        author=email.utils.parseaddr(str(msg.get("from", "")))[1] or None,
        created_at=created,
        metadata={k: v for k, v in parsed.metadata.items() if v},
    )


class ImapConnector(Connector):
    source = "email"

    def _fetch(self, cursor: dict) -> tuple[list[tuple[str, bytes]], dict]:
        c = self.config
        conn = imaplib.IMAP4_SSL(c["host"], int(c.get("port", 993)))
        conn.login(c["username"], c["password"])
        new_cursor, out = dict(cursor), []
        try:
            for folder in c.get("folders", ["INBOX"]):
                conn.select(f'"{folder}"', readonly=True)
                validity = conn.response("UIDVALIDITY")[1][0].decode() if conn.response("UIDVALIDITY")[1] else "0"
                state = cursor.get(folder, {})
                last = int(state.get("uid", 0)) if state.get("validity") == validity else 0
                typ, data = conn.uid("search", None, f"UID {last + 1}:*")
                uids = [int(u) for u in (data[0] or b"").split() if int(u) > last]
                for uid in uids[: int(c.get("max_per_run", 5000))]:
                    typ, msg = conn.uid("fetch", str(uid), "(RFC822)")
                    if msg and isinstance(msg[0], tuple):
                        out.append((f"{folder}:{validity}:{uid}", msg[0][1]))
                    last = max(last, uid)
                new_cursor[folder] = {"validity": validity, "uid": last}
        finally:
            conn.logout()
        return out, new_cursor

    async def sync(self, cursor):
        raws, new_cursor = await asyncio.to_thread(self._fetch, cursor)
        owner = self.config.get("mailbox_owner") or self.config.get("username")
        docs = [message_to_document(raw, self.source, sid, owner, self.config.get("acl")) for sid, raw in raws]
        for i in range(0, len(docs), 100):
            yield SyncBatch(documents=docs[i : i + 100])
        yield SyncBatch(cursor=new_cursor)


class MboxConnector(Connector):
    source = "email"

    async def sync(self, cursor):
        path = Path(self.config["path"]).expanduser()
        owner, acl = self.config.get("mailbox_owner"), self.config.get("acl")
        if path.is_dir():
            items = [(p.name, p.read_bytes()) for p in sorted(path.glob("*.eml"))]
        else:
            items = [(f"{path.name}:{i}", m.as_bytes()) for i, m in enumerate(mailbox.mbox(str(path)))]
        docs = [message_to_document(raw, self.source, sid, owner, acl) for sid, raw in items]
        for i in range(0, len(docs), 100):
            yield SyncBatch(documents=docs[i : i + 100])
        yield SyncBatch(cursor={"imported": len(docs)})
