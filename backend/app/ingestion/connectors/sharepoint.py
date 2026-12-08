"""SharePoint Online / OneDrive connector (Microsoft Graph, app-only auth, drive delta queries).

Config:
    tenant_id, client_id, client_secret   # Entra ID app with Sites.Read.All (application permission)
    site_id: contoso.sharepoint.com,<site-guid>,<web-guid>
    drive_id: optional; default the site's default document library
    organization_acl: [group:all-employees]   # used for items shared with the whole organization

Access: each file's Graph permissions are mapped: users -> ``email:``, groups -> ``group:<display name>``,
organization-wide sharing links -> ``organization_acl``. Files with no readable grant fall back to
``group:sharepoint-<site>`` rather than public.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import PurePath

from app.ingestion.connectors.base import Connector, SyncBatch
from app.ingestion.parsers import MIME_BY_EXT, UnsupportedFormat, parse_file
from app.models.domain import SourceDocument

GRAPH = "https://graph.microsoft.com/v1.0"


class SharePointConnector(Connector):
    source = "sharepoint"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._token: tuple[str, float] | None = None

    async def token(self) -> str:
        if self._token and self._token[1] > time.time() + 60:
            return self._token[0]
        c = self.config
        r = await self.client.post(
            f"https://login.microsoftonline.com/{c['tenant_id']}/oauth2/v2.0/token",
            data={
                "grant_type": "client_credentials",
                "client_id": c["client_id"],
                "client_secret": c["client_secret"],
                "scope": "https://graph.microsoft.com/.default",
            },
        )
        r.raise_for_status()
        d = r.json()
        self._token = (d["access_token"], time.time() + int(d.get("expires_in", 3600)))
        return self._token[0]

    async def get(self, url: str, **kw):
        r = await self.client.get(
            url if url.startswith("http") else GRAPH + url,
            headers={"Authorization": f"Bearer {await self.token()}"},
            **kw,
        )
        r.raise_for_status()
        return r

    async def item_acl(self, drive_id: str, item_id: str) -> list[str]:
        acl: set[str] = set()
        perms = (await self.get(f"/drives/{drive_id}/items/{item_id}/permissions")).json().get("value", [])
        for p in perms:
            link = p.get("link") or {}
            if link.get("scope") == "organization":
                acl.update(self.config.get("organization_acl") or ["group:sharepoint-organization"])
            if link.get("scope") == "anonymous":
                acl.add("public")
            for g in [p.get("grantedToV2"), *(p.get("grantedToIdentitiesV2") or [])]:
                if not g:
                    continue
                user = g.get("user") or g.get("siteUser") or {}
                if user.get("email"):
                    acl.add(f"email:{user['email'].lower()}")
                group = g.get("group") or g.get("siteGroup") or {}
                if group.get("displayName"):
                    acl.add(f"group:{group['displayName']}")
        return sorted(acl) or [f"group:sharepoint-{self.config['site_id'].split(',')[0]}"]

    async def sync(self, cursor):
        site = self.config["site_id"]
        drive_id = self.config.get("drive_id") or (await self.get(f"/sites/{site}/drive")).json()["id"]
        url = cursor.get("delta_link") or f"/drives/{drive_id}/root/delta"
        while url:
            data = (await self.get(url)).json()
            docs, deleted = [], []
            for item in data.get("value", []):
                if "deleted" in item:
                    deleted.append(item["id"])
                    continue
                if "file" not in item:
                    continue
                name = item.get("name", "")
                if PurePath(name).suffix.lower() not in MIME_BY_EXT:
                    continue
                if int(item.get("size", 0)) > int(self.config.get("max_file_mb", 50)) * 1024 * 1024:
                    continue
                content = (
                    await self.get(f"/drives/{drive_id}/items/{item['id']}/content", follow_redirects=True)
                ).content
                try:
                    parsed = parse_file(name, content)
                except (UnsupportedFormat, ValueError):
                    continue
                created = item.get("createdDateTime")
                modified = item.get("lastModifiedDateTime")
                docs.append(
                    SourceDocument(
                        source=self.source,
                        source_id=item["id"],
                        title=parsed.title or name,
                        text=parsed.text,
                        uri=item.get("webUrl"),
                        mime_type=MIME_BY_EXT.get(PurePath(name).suffix.lower()),
                        acl=await self.item_acl(drive_id, item["id"]),
                        author=((item.get("createdBy") or {}).get("user") or {}).get("email"),
                        created_at=datetime.fromisoformat(created.replace("Z", "+00:00")) if created else None,
                        updated_at=datetime.fromisoformat(modified.replace("Z", "+00:00")) if modified else None,
                        metadata={"path": (item.get("parentReference") or {}).get("path", "")},
                        sections=parsed.sections,
                    )
                )
            delta = data.get("@odata.deltaLink")
            url = data.get("@odata.nextLink")
            yield SyncBatch(documents=docs, deleted_source_ids=deleted, cursor={"delta_link": delta} if delta else None)
