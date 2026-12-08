"""Confluence Cloud connector (CQL content search, storage-format bodies, page read restrictions).

Config:
    base_url: https://your-domain.atlassian.net/wiki
    email / api_token
    spaces: [ENG, HR]                  # optional
    acl_map: {ENG: [group:engineering]}  # space key -> ACL; default group:confluence-<key>

Page-level read restrictions, when present, replace the space mapping: restricted users become
``email:`` principals and restricted groups become ``group:`` principals.
"""

from __future__ import annotations

from datetime import datetime

from app.ingestion.connectors.base import Connector, SyncBatch
from app.ingestion.parsers import parse_html
from app.models.domain import SourceDocument

EXPAND = "body.storage,space,version,history,restrictions.read.restrictions.user,restrictions.read.restrictions.group"


def _ts(v: str | None) -> datetime | None:
    return datetime.fromisoformat(v.replace("Z", "+00:00")) if v else None


class ConfluenceConnector(Connector):
    source = "confluence"

    def page_acl(self, page: dict) -> list[str]:
        r = ((page.get("restrictions") or {}).get("read") or {}).get("restrictions") or {}
        users = [u.get("email") for u in (r.get("user") or {}).get("results", []) if u.get("email")]
        groups = [g.get("name") for g in (r.get("group") or {}).get("results", []) if g.get("name")]
        if users or groups:
            return [f"email:{u.lower()}" for u in users] + [f"group:{g}" for g in groups]
        return self.group_acl((page.get("space") or {}).get("key", "unknown"), "confluence")

    def page_to_document(self, page: dict) -> SourceDocument:
        html = ((page.get("body") or {}).get("storage") or {}).get("value", "")
        parsed = parse_html(f"<html><body>{html}</body></html>")
        space = (page.get("space") or {}).get("key", "")
        history = page.get("history") or {}
        base = self.config["base_url"].rstrip("/")
        return SourceDocument(
            source=self.source,
            source_id=str(page["id"]),
            title=page.get("title", ""),
            text=parsed.text,
            uri=base + (page.get("_links") or {}).get("webui", f"/pages/{page['id']}"),
            acl=self.page_acl(page),
            author=((history.get("createdBy") or {}).get("email")),
            created_at=_ts(history.get("createdDate")),
            updated_at=_ts((page.get("version") or {}).get("when")),
            tags=[space] if space else [],
            metadata={"space": space, "version": (page.get("version") or {}).get("number", 0)},
            sections=parsed.sections,
        )

    async def sync(self, cursor):
        base = self.config["base_url"].rstrip("/")
        auth = (self.config["email"], self.config["api_token"])
        cql = ["type=page"]
        if self.config.get("spaces"):
            cql.append("space in (" + ",".join(self.config["spaces"]) + ")")
        if cursor.get("modified"):
            cql.append(f'lastmodified >= "{cursor["modified"]}"')
        params = {"cql": " AND ".join(cql) + " order by lastmodified asc", "expand": EXPAND, "limit": 50}
        url, latest = f"{base}/rest/api/content/search", cursor.get("modified")
        while url:
            r = await self.client.get(url, params=params, auth=auth)
            r.raise_for_status()
            data = r.json()
            docs = [self.page_to_document(p) for p in data.get("results", [])]
            for d in docs:
                if d.updated_at:
                    latest = max(latest or "", d.updated_at.strftime("%Y-%m-%d %H:%M"))
            nxt = (data.get("_links") or {}).get("next")
            url, params = (base + nxt if nxt and not nxt.startswith("http") else nxt), None
            yield SyncBatch(documents=docs, cursor=None if url else {"modified": latest})
