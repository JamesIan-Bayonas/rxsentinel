"""The local owner login protects data APIs, not just the frontend route."""

from pathlib import Path

from fastapi.testclient import TestClient
from rxsentinel.api import create_app

RULES = Path(__file__).resolve().parents[1] / "data" / "rules" / "interactions.json"
HEADERS = {"x-rxsentinel-request": "1"}
OWNER = {"username": "research-owner", "password": "a carefully chosen passphrase"}


def app_client(tmp_path, host="127.0.0.1"):
    app = create_app(
        tmp_path / "absent.sqlite",
        RULES,
        auth_enabled=True,
        auth_path=tmp_path / "owner.json",
    )
    return TestClient(app, client=(host, 51234))


def test_first_run_setup_login_and_logout_protect_data_api(tmp_path):
    with app_client(tmp_path) as client:
        state = client.get("/api/v1/auth/session").json()
        assert state == {"configured": False, "authenticated": False, "username": None}
        assert client.get("/api/v1/catalog/products").status_code == 503
        created = client.post("/api/v1/auth/setup", json=OWNER, headers=HEADERS)
        assert created.status_code == 200
        assert created.json()["authenticated"] is True
        assert "httponly" in created.headers["set-cookie"].lower()
        assert "samesite=strict" in created.headers["set-cookie"].lower()
        assert client.get("/api/v1/catalog/products").status_code == 200
        assert client.post("/api/v1/auth/setup", json=OWNER, headers=HEADERS).status_code == 409
        assert client.post("/api/v1/auth/logout", headers=HEADERS).status_code == 204
        assert client.get("/api/v1/catalog/products").status_code == 401
        assert (
            client.post(
                "/api/v1/auth/login", json={**OWNER, "password": "wrong password"}, headers=HEADERS
            ).status_code
            == 401
        )
        assert client.post("/api/v1/auth/login", json=OWNER, headers=HEADERS).status_code == 200
        assert client.get("/api/v1/catalog/products").status_code == 200
    assert OWNER["password"] not in (tmp_path / "owner.json").read_text(encoding="utf-8")


def test_setup_is_local_and_mutations_need_same_origin_header(tmp_path):
    with app_client(tmp_path, "192.0.2.10") as remote:
        assert remote.post("/api/v1/auth/setup", json=OWNER, headers=HEADERS).status_code == 403
    with app_client(tmp_path) as client:
        assert client.post("/api/v1/auth/setup", json=OWNER).status_code == 403
        assert (
            client.post(
                "/api/v1/auth/setup",
                json=OWNER,
                headers={**HEADERS, "origin": "https://outside.example"},
            ).status_code
            == 403
        )
        assert client.post("/api/v1/auth/setup", json=OWNER, headers=HEADERS).status_code == 200
        assert client.post("/api/v1/medication-audits", json={"medications": []}).status_code == 403


def test_session_cookie_expires_on_server_restart(tmp_path):
    first = app_client(tmp_path)
    first.post("/api/v1/auth/setup", json=OWNER, headers=HEADERS)
    token = first.cookies.get("rxsentinel_session")
    second = app_client(tmp_path)
    second.cookies.set("rxsentinel_session", token)
    assert second.get("/api/v1/auth/session").json()["authenticated"] is False
    assert second.get("/api/v1/catalog/products").status_code == 401


def test_login_rate_limit(tmp_path):
    with app_client(tmp_path) as client:
        client.post("/api/v1/auth/setup", json=OWNER, headers=HEADERS)
        client.post("/api/v1/auth/logout", headers=HEADERS)
        wrong = {**OWNER, "password": "wrong password"}
        for _ in range(5):
            assert client.post("/api/v1/auth/login", json=wrong, headers=HEADERS).status_code == 401
        assert client.post("/api/v1/auth/login", json=OWNER, headers=HEADERS).status_code == 429
