import json

from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import login
from tests.fixtures import make_pdf


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_first_user_is_admin_and_auth_required(client):
    client.post("/api/auth/register", json={"email": "first@corp.com", "password": "password123"})
    client.post("/api/auth/register", json={"email": "second@corp.com", "password": "password123"})
    assert client.get("/api/auth/me", headers=login(client, "first@corp.com")).json()["role"] == "admin"
    assert client.get("/api/auth/me", headers=login(client, "second@corp.com")).json()["role"] == "viewer"
    assert client.get("/api/auth/me").status_code == 401
    assert client.post("/api/auth/token", json={"email": "first@corp.com", "password": "wrongpass"}).status_code == 401


def test_token_pasted_with_prefix_quotes_or_json_is_accepted(client):
    client.post("/api/auth/register", json={"email": "paste@corp.com", "password": "password123"})
    token = login(client, "paste@corp.com")["Authorization"].split(" ", 1)[1]
    for pasted in (
        token,
        f"Bearer {token}",
        f'"{token}"',
        json.dumps({"access_token": token, "token_type": "bearer"}),
    ):
        r = client.get("/api/auth/me", headers={"Authorization": f"Bearer {pasted}"})
        assert r.status_code == 200, pasted
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer not-a-jwt"}).status_code == 401


def test_restart_with_memory_index_lets_documents_be_reindexed(settings):
    body = {"title": "Stock options", "text": "All employees receive stock options that vest over 4 years.", "acl": []}
    question = {"question": "How do stock options vest?", "stream": False, "use_cache": False}
    with TestClient(create_app(settings)) as c:
        c.post("/api/auth/register", json={"email": "admin@corp.com", "password": "password123"})
        h = login(c, "admin@corp.com")
        assert c.post("/api/documents/text", headers=h, json=body).json()["status"] == "created"
        assert "4 years" in c.post("/api/chat", headers=h, json=question).json()["answer"]
    # A new process: the in-memory index is empty again, but users and the metadata database survive.
    with TestClient(create_app(settings)) as c:
        h = login(c, "admin@corp.com")
        assert c.get("/api/documents", headers=h).json() == []
        assert c.post("/api/documents/text", headers=h, json=body).json()["status"] == "created"
        assert "4 years" in c.post("/api/chat", headers=h, json=question).json()["answer"]


def test_viewers_cannot_ingest_and_editors_cannot_overgrant(client, users):
    body = {"title": "x", "text": "hello", "acl": []}
    assert client.post("/api/documents/text", headers=users["sales"], json=body).status_code == 403
    body["acl"] = ["group:sales"]
    assert client.post("/api/documents/text", headers=users["eng"], json=body).status_code == 403
    body["acl"] = ["group:engineering"]
    assert client.post("/api/documents/text", headers=users["eng"], json=body).status_code == 201


def seed(client, users):
    admin = users["admin"]
    docs = [
        (
            "Postgres failover runbook",
            "To fail over Postgres, promote the replica with pg_ctl promote and update "
            "the DNS record db-primary. Ticket PLAT-1423 tracks automation.",
            ["group:engineering"],
        ),
        (
            "EMEA sales targets",
            "EMEA quarterly sales targets were raised by 12 percent for Q3.",
            ["group:sales"],
        ),
        ("Expense policy", "Submit expenses within 30 days. Receipts are required above 25 dollars.", []),
    ]
    for title, text, acl in docs:
        r = client.post("/api/documents/text", headers=admin, json={"title": title, "text": text, "acl": acl})
        assert r.status_code == 201, r.text


def test_search_respects_document_acls(client, users):
    seed(client, users)
    q = {"query": "how do I fail over postgres PLAT-1423"}
    eng = client.post("/api/search", headers=users["eng"], json=q).json()
    assert eng["hits"][0]["title"] == "Postgres failover runbook"
    for who in ("sales", "outsider"):
        hits = client.post("/api/search", headers=users[who], json=q).json()["hits"]
        assert all(h["title"] != "Postgres failover runbook" for h in hits), who
    titles = {d["title"] for d in client.get("/api/documents", headers=users["outsider"]).json()}
    assert titles == {"Expense policy"}


def test_chat_cites_sources_and_caches(client, users):
    seed(client, users)
    body = {"question": "What is the deadline for submitting expenses?", "stream": False}
    r1 = client.post("/api/chat", headers=users["sales"], json=body).json()
    assert "30 days" in r1["answer"]
    assert r1["citations"] and r1["citations"][0]["title"] == "Expense policy"
    assert r1["cached"] is None
    r2 = client.post("/api/chat", headers=users["sales"], json=body).json()
    assert r2["cached"] == "exact" and r2["answer"] == r1["answer"]
    # a user with a different access scope never gets another scope's cache entry
    r3 = client.post("/api/chat", headers=users["eng"], json=body).json()
    assert r3["cached"] is None
    # ingesting changes the corpus version, which invalidates cached answers
    client.post("/api/documents/text", headers=users["admin"], json={"title": "New", "text": "unrelated", "acl": []})
    r4 = client.post("/api/chat", headers=users["sales"], json=body).json()
    assert r4["cached"] is None


def test_chat_streams_sse_and_keeps_history(client, users):
    seed(client, users)
    with client.stream(
        "POST", "/api/chat", headers=users["eng"], json={"question": "How do we fail over Postgres?"}
    ) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    types = [e["type"] for e in events]
    assert types[0] == "meta" and "sources" in types and "delta" in types and types[-1] == "done"
    conv_id = events[-1]["conversation_id"]
    follow = client.post(
        "/api/chat",
        headers=users["eng"],
        json={"question": "Which ticket tracks it?", "conversation_id": conv_id, "stream": False},
    )
    assert follow.status_code == 200
    msgs = client.get(f"/api/conversations/{conv_id}", headers=users["eng"]).json()
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    # another user cannot read or continue the conversation
    assert client.get(f"/api/conversations/{conv_id}", headers=users["sales"]).status_code == 404
    assert (
        client.post(
            "/api/chat",
            headers=users["sales"],
            json={"question": "x", "conversation_id": conv_id, "stream": False},
        ).status_code
        == 404
    )


def test_upload_pdf_and_reupload_is_unchanged(client, users):
    files = {"file": ("handbook.pdf", make_pdf(["Vacation policy is 25 days per year"]), "application/pdf")}
    r = client.post("/api/documents/upload", headers=users["eng"], files=files, data={"acl": "group:engineering"})
    assert r.status_code == 201 and r.json()["status"] == "created"
    r2 = client.post("/api/documents/upload", headers=users["eng"], files=files, data={"acl": "group:engineering"})
    assert r2.json()["status"] == "unchanged"
    hits = client.post("/api/search", headers=users["eng"], json={"query": "vacation days"}).json()["hits"]
    assert hits[0]["section"] == "page 1"
    bad = {"file": ("x.exe", b"MZ", "application/octet-stream")}
    assert client.post("/api/documents/upload", headers=users["eng"], files=bad).status_code == 415


def test_delete_document(client, users):
    r = client.post(
        "/api/documents/text",
        headers=users["eng"],
        json={"title": "Temp", "text": "zebra crossing policy", "acl": ["group:engineering"]},
    ).json()
    assert client.delete(f"/api/documents/{r['document_id']}", headers=users["sales"]).status_code == 403
    assert client.delete(f"/api/documents/{r['document_id']}", headers=users["eng"]).status_code == 204
    hits = client.post("/api/search", headers=users["eng"], json={"query": "zebra crossing"}).json()["hits"]
    assert hits == []
