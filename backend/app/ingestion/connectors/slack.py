"""Slack connector (Web API with a bot token).

Documents: each thread (root plus replies) is one document; messages outside threads are grouped into
one document per channel per day. Each sync re-reads the current day of every channel so day documents
stay complete; the content hash skips anything unchanged.

Access: public channels map to ``public_channel_acl`` (default ``group:slack``, i.e. workspace members);
private channels map to their members' emails (``users:read.email`` scope).

Config:
    token: xoxb-...   (scopes: channels:read channels:history groups:read groups:history users:read users:read.email)
    channels: [C0123, C0456]   # optional allow-list of channel ids
    public_channel_acl: [group:slack]
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime

from app.ingestion.connectors.base import Connector, SyncBatch
from app.models.domain import SourceDocument

API = "https://slack.com/api/"


class SlackError(RuntimeError):
    pass


def day_start(ts: float) -> float:
    d = datetime.fromtimestamp(ts, UTC)
    return datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp()


class SlackConnector(Connector):
    source = "slack"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._users: dict[str, dict] = {}

    async def call(self, method: str, **params) -> dict:
        r = await self.client.get(
            API + method, params=params, headers={"Authorization": f"Bearer {self.config['token']}"}
        )
        r.raise_for_status()
        data = r.json()
        if not data.get("ok"):
            raise SlackError(f"{method}: {data.get('error')}")
        return data

    async def paged(self, method: str, key: str, **params):
        cursor = None
        while True:
            data = await self.call(method, **params, **({"cursor": cursor} if cursor else {}))
            for item in data.get(key, []):
                yield item
            cursor = (data.get("response_metadata") or {}).get("next_cursor")
            if not cursor:
                return

    async def user(self, uid: str) -> dict:
        if uid not in self._users:
            try:
                self._users[uid] = (await self.call("users.info", user=uid)).get("user", {})
            except SlackError:
                self._users[uid] = {}
        return self._users[uid]

    async def user_name(self, uid: str | None) -> str:
        if not uid:
            return "bot"
        u = await self.user(uid)
        return u.get("real_name") or u.get("name") or uid

    async def channel_acl(self, ch: dict) -> list[str]:
        if not ch.get("is_private"):
            return list(self.config.get("public_channel_acl") or ["group:slack"])
        emails = []
        async for uid in self.paged("conversations.members", "members", channel=ch["id"], limit=200):
            email = ((await self.user(uid)).get("profile") or {}).get("email")
            if email:
                emails.append(f"email:{email.lower()}")
        return emails or [f"group:slack-{ch.get('name', ch['id'])}"]

    async def render(self, messages: list[dict]) -> str:
        lines = []
        for m in messages:
            when = datetime.fromtimestamp(float(m["ts"]), UTC).strftime("%Y-%m-%d %H:%M")
            lines.append(f"[{when}] {await self.user_name(m.get('user'))}: {m.get('text', '')}")
        return "\n".join(lines)

    async def sync(self, cursor):
        allow = set(self.config.get("channels") or [])
        new_cursor = dict(cursor)
        async for ch in self.paged(
            "conversations.list", "channels", types="public_channel,private_channel", exclude_archived="true", limit=200
        ):
            if (allow and ch["id"] not in allow) or not ch.get("is_member"):
                continue
            last = float(cursor.get(ch["id"], 0))
            oldest = day_start(last) if last else 0
            acl = await self.channel_acl(ch)
            loose: dict[str, list[dict]] = defaultdict(list)
            docs: list[SourceDocument] = []
            latest = last
            async for m in self.paged(
                "conversations.history", "messages", channel=ch["id"], oldest=str(oldest), limit=200
            ):
                if m.get("subtype") in ("channel_join", "channel_leave"):
                    continue
                latest = max(latest, float(m["ts"]))
                if m.get("reply_count"):
                    replies = [
                        r
                        async for r in self.paged(
                            "conversations.replies", "messages", channel=ch["id"], ts=m["ts"], limit=200
                        )
                    ]
                    latest = max([latest, *(float(r["ts"]) for r in replies)])
                    docs.append(
                        SourceDocument(
                            source=self.source,
                            source_id=f"{ch['id']}:{m['ts']}",
                            title=f"#{ch.get('name', ch['id'])}: {m.get('text', '')[:80]}",
                            text=await self.render(replies or [m]),
                            acl=acl,
                            author=await self.user_name(m.get("user")),
                            created_at=datetime.fromtimestamp(float(m["ts"]), UTC),
                            tags=[ch.get("name", ch["id"])],
                            metadata={"channel": ch.get("name", ch["id"])},
                        )
                    )
                elif not m.get("thread_ts") or m.get("thread_ts") == m.get("ts"):
                    day = datetime.fromtimestamp(float(m["ts"]), UTC).date().isoformat()
                    loose[day].append(m)
            for day, msgs in loose.items():
                msgs.sort(key=lambda m: float(m["ts"]))
                docs.append(
                    SourceDocument(
                        source=self.source,
                        source_id=f"{ch['id']}:{day}",
                        title=f"#{ch.get('name', ch['id'])} on {day}",
                        text=await self.render(msgs),
                        acl=acl,
                        created_at=datetime.fromisoformat(day).replace(tzinfo=UTC),
                        tags=[ch.get("name", ch["id"])],
                        metadata={"channel": ch.get("name", ch["id"])},
                    )
                )
            new_cursor[ch["id"]] = str(latest)
            yield SyncBatch(documents=docs)
        yield SyncBatch(cursor=new_cursor)
