"""Jira Cloud connector (REST v3, enhanced JQL search with token pagination).

Config:
    base_url: https://your-domain.atlassian.net
    email / api_token: an Atlassian account and API token (read access to the projects)
    projects: [SUP, OPS]        # optional; default all visible projects
    acl_map: {SUP: [group:support]}  # project key -> ACL; default group:jira-<key>
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.ingestion.connectors.base import Connector, SyncBatch
from app.models.domain import SourceDocument

FIELDS = "summary,description,comment,labels,project,reporter,created,updated,status,issuetype,priority"


def adf_to_text(node: Any) -> str:
    """Atlassian Document Format to plain text (paragraphs, lists, code, mentions)."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(adf_to_text(n) for n in node)
    t = node.get("type")
    if t == "text":
        return node.get("text", "")
    if t == "hardBreak":
        return "\n"
    if t == "mention":
        return node.get("attrs", {}).get("text", "")
    inner = adf_to_text(node.get("content", []))
    if t in ("paragraph", "heading", "codeBlock", "blockquote", "panel"):
        return inner.strip() + "\n\n"
    if t == "listItem":
        return "- " + inner.strip() + "\n"
    if t in ("bulletList", "orderedList"):
        return inner + "\n"
    if t == "tableRow":
        return " | ".join(adf_to_text(c).strip() for c in node.get("content", [])) + "\n"
    return inner


def parse_time(v: str | None) -> datetime | None:
    if not v:
        return None
    return datetime.strptime(v, "%Y-%m-%dT%H:%M:%S.%f%z")


class JiraConnector(Connector):
    source = "jira"

    def issue_to_document(self, issue: dict) -> SourceDocument:
        f = issue["fields"]
        key = issue["key"]
        project = (f.get("project") or {}).get("key", key.split("-")[0])
        parts = [adf_to_text(f.get("description")).strip()]
        for c in (f.get("comment") or {}).get("comments", []):
            author = (c.get("author") or {}).get("displayName", "unknown")
            parts.append(f"Comment by {author} ({c.get('created', '')[:10]}):\n{adf_to_text(c.get('body')).strip()}")
        header = (
            f"{key}: {f.get('summary', '')}\nType: {(f.get('issuetype') or {}).get('name', '')} | "
            f"Status: {(f.get('status') or {}).get('name', '')} | Priority: {(f.get('priority') or {}).get('name', '')}"
        )
        return SourceDocument(
            source=self.source,
            source_id=key,
            title=f"{key}: {f.get('summary', '')}",
            text=header + "\n\n" + "\n\n".join(p for p in parts if p),
            uri=f"{self.config['base_url'].rstrip('/')}/browse/{key}",
            acl=self.group_acl(project, "jira"),
            author=(f.get("reporter") or {}).get("emailAddress") or (f.get("reporter") or {}).get("displayName"),
            created_at=parse_time(f.get("created")),
            updated_at=parse_time(f.get("updated")),
            tags=[project, *(f.get("labels") or [])],
            metadata={"project": project, "status": (f.get("status") or {}).get("name", "")},
        )

    async def sync(self, cursor):
        base = self.config["base_url"].rstrip("/")
        auth = (self.config["email"], self.config["api_token"])
        clauses = []
        if self.config.get("projects"):
            clauses.append("project in (" + ",".join(self.config["projects"]) + ")")
        if cursor.get("updated"):
            clauses.append(f'updated >= "{cursor["updated"]}"')
        jql = (" AND ".join(clauses) + " " if clauses else "") + "ORDER BY updated ASC"
        token, latest = None, cursor.get("updated")
        while True:
            params = {"jql": jql, "fields": FIELDS, "maxResults": 100}
            if token:
                params["nextPageToken"] = token
            r = await self.client.get(f"{base}/rest/api/3/search/jql", params=params, auth=auth)
            r.raise_for_status()
            data = r.json()
            docs = [self.issue_to_document(i) for i in data.get("issues", [])]
            for d in docs:
                if d.updated_at:
                    latest = max(latest or "", d.updated_at.strftime("%Y-%m-%d %H:%M"))
            token = data.get("nextPageToken")
            last = data.get("isLast", True) or not token
            yield SyncBatch(documents=docs, cursor={"updated": latest} if last else None)
            if last:
                return
