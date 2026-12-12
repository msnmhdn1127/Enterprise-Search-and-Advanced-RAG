"""Connectors against recorded-shape API fixtures (httpx.MockTransport), plus the sync runner."""

import httpx
import pytest

from app.core.config import Settings
from app.core.container import Container
from app.core.rbac import Principal, can_read
from app.ingestion.connectors import build_connector
from app.ingestion.connectors.jira import adf_to_text
from app.ingestion.connectors.runner import run_sync


def mock(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def collect(connector, cursor=None):
    docs, deleted, final = [], [], None
    async for b in connector.sync(cursor or {}):
        docs += b.documents
        deleted += b.deleted_source_ids
        final = b.cursor or final
    return docs, deleted, final


ADF = {
    "type": "doc",
    "content": [
        {"type": "paragraph", "content": [{"type": "text", "text": "Streaming latency doubled."}]},
        {
            "type": "bulletList",
            "content": [
                {
                    "type": "listItem",
                    "content": [{"type": "paragraph", "content": [{"type": "text", "text": "region us-east"}]}],
                }
            ],
        },
    ],
}


def test_adf_to_text():
    t = adf_to_text(ADF)
    assert "Streaming latency doubled." in t and "- region us-east" in t


async def test_jira_paginates_and_maps_acl():
    pages = {
        None: {
            "issues": [
                {
                    "key": "SUP-1",
                    "fields": {
                        "summary": "Latency spike",
                        "description": ADF,
                        "labels": ["p1"],
                        "project": {"key": "SUP"},
                        "reporter": {"emailAddress": "dana@corp.com"},
                        "created": "2026-01-02T10:00:00.000+0000",
                        "updated": "2026-01-03T11:30:00.000+0000",
                        "status": {"name": "Open"},
                        "comment": {
                            "comments": [
                                {
                                    "author": {"displayName": "Sam"},
                                    "created": "2026-01-03",
                                    "body": {
                                        "type": "doc",
                                        "content": [
                                            {"type": "paragraph", "content": [{"type": "text", "text": "Rolled back."}]}
                                        ],
                                    },
                                }
                            ]
                        },
                    },
                }
            ],
            "nextPageToken": "p2",
            "isLast": False,
        },
        "p2": {
            "issues": [
                {
                    "key": "OPS-7",
                    "fields": {
                        "summary": "Laptop",
                        "project": {"key": "OPS"},
                        "updated": "2026-01-04T09:00:00.000+0000",
                    },
                }
            ],
            "isLast": True,
        },
    }
    seen = []

    def handler(req: httpx.Request):
        seen.append(dict(req.url.params))
        return httpx.Response(200, json=pages[req.url.params.get("nextPageToken")])

    conn = build_connector(
        "j",
        {
            "type": "jira",
            "base_url": "https://x.atlassian.net",
            "email": "a",
            "api_token": "t",
            "acl_map": {"SUP": ["group:support"]},
        },
        mock(handler),
    )
    docs, _, cursor = await collect(conn, {"updated": "2026-01-01 00:00"})
    assert [d.source_id for d in docs] == ["SUP-1", "OPS-7"]
    assert 'updated >= "2026-01-01 00:00"' in seen[0]["jql"]
    assert docs[0].acl == ["group:support"] and docs[1].acl == ["group:jira-ops"]
    assert "Rolled back." in docs[0].text and docs[0].uri == "https://x.atlassian.net/browse/SUP-1"
    assert cursor == {"updated": "2026-01-04 09:00"}


async def test_confluence_restrictions_override_space_acl():
    page = lambda pid, restricted: {  # noqa: E731
        "id": pid,
        "title": f"Page {pid}",
        "space": {"key": "ENG"},
        "version": {"when": "2026-02-01T00:00:00Z"},
        "body": {"storage": {"value": "<h1>Runbook</h1><p>Promote the replica.</p>"}},
        "_links": {"webui": f"/spaces/ENG/pages/{pid}"},
        "restrictions": {
            "read": {
                "restrictions": {
                    "user": {"results": [{"email": "Lead@corp.com"}] if restricted else []},
                    "group": {"results": [{"name": "sre"}] if restricted else []},
                }
            }
        },
    }

    def handler(req):
        if "cursor" in str(req.url):
            return httpx.Response(200, json={"results": [page("2", True)], "_links": {}})
        return httpx.Response(
            200, json={"results": [page("1", False)], "_links": {"next": "/rest/api/content/search?cursor=abc"}}
        )

    conn = build_connector(
        "c",
        {
            "type": "confluence",
            "base_url": "https://x.atlassian.net/wiki",
            "email": "a",
            "api_token": "t",
            "acl_map": {"ENG": ["group:engineering"]},
        },
        mock(handler),
    )
    docs, _, cursor = await collect(conn)
    assert docs[0].acl == ["group:engineering"]
    assert sorted(docs[1].acl) == ["email:lead@corp.com", "group:sre"]
    assert "# Runbook" in docs[0].text and docs[0].uri == "https://x.atlassian.net/wiki/spaces/ENG/pages/1"
    assert cursor == {"modified": "2026-02-01 00:00"}


async def test_slack_threads_days_and_private_channel_acl():
    def handler(req):
        m = req.url.path.rsplit("/", 1)[-1]
        p = req.url.params
        if m == "conversations.list":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "channels": [
                        {"id": "C1", "name": "general", "is_member": True},
                        {"id": "C2", "name": "secret", "is_private": True, "is_member": True},
                        {"id": "C3", "name": "notjoined", "is_member": False},
                    ],
                },
            )
        if m == "conversations.history":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1767261600.000100",
                            "user": "U1",
                            "text": "Deploy is done",
                            "reply_count": 1,
                            "thread_ts": "1767261600.000100",
                        },
                        {"ts": "1767265200.000200", "user": "U2", "text": "lunch?"},
                    ],
                },
            )
        if m == "conversations.replies":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "messages": [
                        {"ts": p["ts"], "user": "U1", "text": "Deploy is done"},
                        {"ts": "1767262000.000300", "user": "U2", "text": "Thanks!"},
                    ],
                },
            )
        if m == "conversations.members":
            return httpx.Response(200, json={"ok": True, "members": ["U1"]})
        if m == "users.info":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "user": {
                        "real_name": {"U1": "Dana", "U2": "Sam"}[p["user"]],
                        "profile": {"email": {"U1": "dana@corp.com", "U2": "sam@corp.com"}[p["user"]]},
                    },
                },
            )
        return httpx.Response(200, json={"ok": False, "error": "unknown_method"})

    conn = build_connector(
        "s", {"type": "slack", "token": "xoxb", "public_channel_acl": ["group:staff"]}, mock(handler)
    )
    docs, _, cursor = await collect(conn)
    by_id = {d.source_id: d for d in docs}
    thread = by_id["C1:1767261600.000100"]
    assert "Dana: Deploy is done" in thread.text and "Sam: Thanks!" in thread.text
    assert thread.acl == ["group:staff"]
    assert by_id["C1:2026-01-01"].text.endswith("Sam: lunch?")
    assert by_id["C2:1767261600.000100"].acl == ["email:dana@corp.com"]
    assert set(cursor) == {"C1", "C2"} and float(cursor["C1"]) == 1767265200.0002


async def test_sharepoint_delta_permissions_and_deletes():
    from tests.fixtures import make_docx

    def handler(req):
        path = req.url.path
        if "oauth2" in path:
            return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
        assert req.headers["authorization"] == "Bearer tok"
        if path.endswith("/drive"):
            return httpx.Response(200, json={"id": "D1"})
        if path.endswith("/root/delta"):
            return httpx.Response(
                200,
                json={
                    "value": [
                        {
                            "id": "F1",
                            "name": "plan.docx",
                            "file": {},
                            "size": 100,
                            "webUrl": "https://sp/plan.docx",
                            "lastModifiedDateTime": "2026-03-01T00:00:00Z",
                        },
                        {"id": "F2", "name": "tool.exe", "file": {}, "size": 10},
                        {"id": "F3", "deleted": {}},
                    ],
                    "@odata.deltaLink": "https://graph.microsoft.com/v1.0/drives/D1/root/delta?token=next",
                },
            )
        if path.endswith("/F1/content"):
            return httpx.Response(200, content=make_docx("Sales Plan", ["Grow EMEA."]))
        if path.endswith("/F1/permissions"):
            return httpx.Response(
                200,
                json={
                    "value": [
                        {"grantedToV2": {"user": {"email": "Dana@corp.com"}}},
                        {"grantedToV2": {"siteGroup": {"displayName": "Sales Members"}}},
                        {"link": {"scope": "organization"}},
                    ]
                },
            )
        return httpx.Response(404)

    conn = build_connector(
        "sp",
        {
            "type": "sharepoint",
            "tenant_id": "t",
            "client_id": "c",
            "client_secret": "s",
            "site_id": "corp.sharepoint.com,a,b",
            "organization_acl": ["group:all"],
        },
        mock(handler),
    )
    docs, deleted, cursor = await collect(conn)
    assert [d.source_id for d in docs] == ["F1"] and deleted == ["F3"]
    assert docs[0].acl == ["email:dana@corp.com", "group:Sales Members", "group:all"]
    assert "EMEA" in docs[0].text
    assert cursor == {"delta_link": "https://graph.microsoft.com/v1.0/drives/D1/root/delta?token=next"}


async def test_mbox_acl_from_recipients_and_runner(tmp_path):
    (tmp_path / "a.eml").write_bytes(
        b"Message-ID: <m1@corp.com>\nFrom: Dana <dana@corp.com>\nTo: sam@corp.com\nSubject: Offsite\n"
        b"Date: Mon, 1 Sep 2025 10:00:00 +0000\n\nThe offsite is in Lisbon."
    )
    s = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path}/t.db",
        embedding_provider="hash",
        llm_provider="extractive",
        jwt_secret="x" * 32,
    )
    c = Container.build(s)
    await c.start()
    conn = build_connector("mail", {"type": "mbox", "path": str(tmp_path), "mailbox_owner": "boss@corp.com"})
    report = await run_sync(c, conn)
    assert report.created == 1 and report.status == "ok"
    again = build_connector("mail", {"type": "mbox", "path": str(tmp_path), "mailbox_owner": "boss@corp.com"})
    assert (await run_sync(c, again)).unchanged == 1
    sam = Principal(user_id="u2", email="sam@corp.com")
    eve = Principal(user_id="u3", email="eve@corp.com")
    hits = (await c.search.search("offsite Lisbon", sam.acl_principals)).hits
    assert hits and hits[0].chunk.source == "email" and can_read(sam, hits[0].chunk.acl)
    assert (await c.search.search("offsite Lisbon", eve.acl_principals)).hits == []
    await c.stop()


def test_unknown_connector_type():
    with pytest.raises(ValueError):
        build_connector("x", {"type": "nope"})


def test_connectors_admin_api(client, users, tmp_path, settings):
    assert client.get("/api/admin/connectors", headers=users["eng"]).status_code == 403
    assert client.get("/api/admin/connectors", headers=users["admin"]).json() == []
    assert client.post("/api/admin/connectors/none/sync", headers=users["admin"]).status_code == 404
