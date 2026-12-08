import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def settings(tmp_path):
    return Settings(
        environment="test",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        vector_backend="memory",
        keyword_backend="memory",
        cache_backend="memory",
        embedding_provider="hash",
        llm_provider="extractive",
        jwt_secret="test-secret-test-secret-test-secret",
        chunk_size=300,
        chunk_overlap=40,
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def login(client, email, password="password123"):
    r = client.post("/api/auth/token", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture
def users(client):
    """admin (first user), an engineering editor, a sales viewer, and an outsider with no groups."""
    for email in ("admin@corp.com", "eng@corp.com", "sales@corp.com", "outsider@corp.com"):
        assert client.post("/api/auth/register", json={"email": email, "password": "password123"}).status_code == 201
    admin = login(client, "admin@corp.com")
    ids = {u["email"]: u["id"] for u in client.get("/api/admin/users", headers=admin).json()}
    client.patch(
        f"/api/admin/users/{ids['eng@corp.com']}",
        headers=admin,
        json={"role": "editor", "groups": ["engineering"]},
    )
    client.patch(f"/api/admin/users/{ids['sales@corp.com']}", headers=admin, json={"groups": ["sales"]})
    return {
        "admin": admin,
        "eng": login(client, "eng@corp.com"),
        "sales": login(client, "sales@corp.com"),
        "outsider": login(client, "outsider@corp.com"),
        "ids": ids,
    }
