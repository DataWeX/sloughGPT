"""
Tests for the Library router — per-workspace file catalog (GET/POST/DELETE
/library, register, get, remove, share, stats, verify, scan, sync-catalog).

The LibraryRouter delegates to a module-level FileRegistry singleton; each
test resets it and points it at a temp directory so persisted state never
leaks between tests.

Note: query-parameter Pydantic models are bound as request bodies by this
FastAPI version, so GET endpoints that take a query model receive their
fields as a JSON body. Primitive query params use ``params=``.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from infrastructure.exception_handlers import register_all_handlers
from infrastructure.auth import require_auth_if_enabled
from apps.api.server.routers.library import router

from domain.infrastructure._internal.file_registry import (
    FileRegistry,
    reset_file_registry,
)


@pytest.fixture
def tmp_registry_root(tmp_path: Path) -> Path:
    root = tmp_path / "library-registry"
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture
def app(tmp_registry_root: Path) -> FastAPI:
    _app = FastAPI()
    register_all_handlers(_app)

    async def no_auth():
        return {"sub": "anonymous"}

    _app.dependency_overrides[require_auth_if_enabled] = no_auth

    # Keep the patch active for the whole fixture lifetime: get_file_registry()
    # is called per-request, not at route-registration time.
    _patch = patch(
        "apps.api.server.routers.library.get_file_registry",
        # side_effect creates a fresh registry per call (return_value would share
        # one instance across all tests, leaking state).
        side_effect=lambda: FileRegistry(tmp_registry_root),
    )
    _patch.start()
    _app.include_router(router)
    yield _app
    _patch.stop()


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def _reset_registry():
    reset_file_registry()
    # Also clear the library router's cached registry so state doesn't leak
    # between tests (each test gets a fresh tmp_registry_root).
    import apps.api.server.routers.library as lib_mod
    lib_mod._registry = None
    yield
    reset_file_registry()
    lib_mod._registry = None


WS = "ws-test"
USER = "anonymous"


def get_json(client: TestClient, path: str, **query):
    """GET with Pydantic query-model fields sent as JSON body."""
    return client.request("GET", path, json=query)


class TestListFiles:
    """GET /library"""

    def test_returns_empty_list_initially(self, client: TestClient):
        resp = get_json(client, "/library", workspace_id=WS)
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"] == []
        assert body["meta"]["total"] == 0
        assert body["meta"]["workspace_id"] == WS

    def test_returns_registered_files(self, client: TestClient, tmp_path: Path):
        # Register against a real file so the registry accepts it
        real_file = tmp_path / "foo.txt"
        real_file.write_bytes(b"hello")
        client.post(
            "/library/register",
            json={
                "kind": "upload",
                "path": str(real_file),
                "workspace_id": WS,
                "name": "myfile.txt",
                "source": "upload",
            },
        )
        resp = get_json(client, "/library", workspace_id=WS)
        assert resp.status_code == 200
        body = resp.json()
        assert body["meta"]["total"] == 1
        assert body["data"][0]["name"] == "myfile.txt"
        assert body["data"][0]["kind"] == "upload"
        # file_id is derived from the path basename, not the display name
        assert body["data"][0]["file_id"].startswith("upload:foo.txt:")

    def test_pagination(self, client: TestClient, tmp_path: Path):
        for i in range(5):
            real_file = tmp_path / f"file{i}.txt"
            real_file.write_bytes(b"x")
            client.post(
                "/library/register",
                json={
                    "kind": "upload",
                    "path": str(real_file),
                    "workspace_id": WS,
                    "name": f"file{i}.txt",
                    "source": "upload",
                },
            )
        resp = get_json(client, "/library", workspace_id=WS, limit=2, offset=1)
        assert resp.status_code == 200
        body = resp.json()
        assert body["meta"]["total"] == 5
        assert body["meta"]["returned"] == 2
        assert body["meta"]["offset"] == 1
        assert len(body["data"]) == 2

    def test_filter_by_kind(self, client: TestClient, tmp_path: Path):
        real_file = tmp_path / "m.bin"
        real_file.write_bytes(b"x")
        client.post(
            "/library/register",
            json={"kind": "model", "path": str(real_file), "workspace_id": WS, "name": "model.bin", "source": "local"},
        )
        real_file2 = tmp_path / "d.txt"
        real_file2.write_bytes(b"y")
        client.post(
            "/library/register",
            json={"kind": "upload", "path": str(real_file2), "workspace_id": WS, "name": "data.txt", "source": "upload"},
        )
        resp = get_json(client, "/library", workspace_id=WS, kind="model")
        assert resp.status_code == 200
        body = resp.json()
        assert body["meta"]["total"] == 1
        assert body["data"][0]["kind"] == "model"


class TestRegister:
    """POST /library/register"""

    def test_registers_file(self, client: TestClient, tmp_path: Path):
        real_file = tmp_path / "foo.txt"
        real_file.write_bytes(b"hello")
        resp = client.post(
            "/library/register",
            json={
                "kind": "upload",
                "path": str(real_file),
                "workspace_id": WS,
                "name": "myfile.txt",
                "source": "upload",
                "tags": ["tag1"],
                "meta": {"key": "val"},
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"]["name"] == "myfile.txt"
        assert body["data"]["kind"] == "upload"
        assert body["data"]["tags"] == ["tag1"]
        assert body["data"]["meta"] == {"key": "val"}
        assert body["data"]["user_id"] == USER
        assert body["data"]["workspace_id"] == WS

    def test_rejects_unknown_kind(self, client: TestClient, tmp_path: Path):
        real_file = tmp_path / "foo.txt"
        real_file.write_bytes(b"hello")
        resp = client.post(
            "/library/register",
            json={
                "kind": "not-a-kind",
                "path": str(real_file),
                "workspace_id": WS,
                "name": "foo.txt",
            },
        )
        assert resp.status_code == 422


class TestGetFile:
    """GET /library/{file_id}"""

    def test_returns_registered_file(self, client: TestClient, tmp_path: Path):
        real_file = tmp_path / "foo.txt"
        real_file.write_bytes(b"hello")
        reg = client.post(
            "/library/register",
            json={
                "kind": "upload",
                "path": str(real_file),
                "workspace_id": WS,
                "name": "myfile.txt",
                "source": "upload",
            },
        )
        file_id = reg.json()["data"]["file_id"]

        resp = client.get(f"/library/{file_id}", params={"workspace_id": WS})
        assert resp.status_code == 200
        assert resp.json()["data"]["file_id"] == file_id

    def test_404_when_not_found(self, client: TestClient):
        resp = client.get("/library/nope:file:0000", params={"workspace_id": WS})
        assert resp.status_code == 404


class TestRemoveFile:
    """DELETE /library/{file_id}"""

    def test_removes_owned_file(self, client: TestClient, tmp_path: Path):
        real_file = tmp_path / "foo.txt"
        real_file.write_bytes(b"hello")
        reg = client.post(
            "/library/register",
            json={
                "kind": "upload",
                "path": str(real_file),
                "workspace_id": WS,
                "name": "myfile.txt",
                "source": "upload",
            },
        )
        file_id = reg.json()["data"]["file_id"]

        resp = client.delete(f"/library/{file_id}", params={"workspace_id": WS})
        assert resp.status_code == 200
        assert resp.json()["data"]["removed"] is True

        # Gone after removal
        get_resp = client.get(f"/library/{file_id}", params={"workspace_id": WS})
        assert get_resp.status_code == 404

    def test_404_when_not_owned(self, client: TestClient, tmp_path: Path):
        resp = client.delete("/library/nope:file:0000", params={"workspace_id": WS})
        assert resp.status_code == 404


class TestShare:
    """POST /library/share"""

    def test_shares_file_with_workspace(self, client: TestClient, tmp_path: Path):
        real_file = tmp_path / "foo.txt"
        real_file.write_bytes(b"hello")
        reg = client.post(
            "/library/register",
            json={
                "kind": "upload",
                "path": str(real_file),
                "workspace_id": WS,
                "name": "myfile.txt",
                "source": "upload",
            },
        )
        file_id = reg.json()["data"]["file_id"]

        resp = client.post(
            "/library/share",
            json={
                "file_id": file_id,
                "from_workspace_id": WS,
                "to_workspace_id": "ws-other",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["data"]["shared"] is True
        assert resp.json()["data"]["to_workspace_id"] == "ws-other"

    def test_400_when_file_not_found(self, client: TestClient):
        resp = client.post(
            "/library/share",
            json={
                "file_id": "nope:file:0000",
                "from_workspace_id": WS,
                "to_workspace_id": "ws-other",
            },
        )
        assert resp.status_code == 400


class TestStats:
    """GET /library/stats"""

    def test_returns_counts_and_bytes(self, client: TestClient, tmp_path: Path):
        real_file = tmp_path / "m.bin"
        real_file.write_bytes(b"x" * 100)
        client.post(
            "/library/register",
            json={"kind": "model", "path": str(real_file), "workspace_id": WS, "name": "m.bin", "source": "local"},
        )
        real_file2 = tmp_path / "d.txt"
        real_file2.write_bytes(b"y")
        client.post(
            "/library/register",
            json={"kind": "upload", "path": str(real_file2), "workspace_id": WS, "name": "d.txt", "source": "upload"},
        )
        resp = client.get("/library/stats", params={"workspace_id": WS})
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"]["workspace_id"] == WS
        assert body["data"]["total"] == 2
        assert body["data"]["by_kind"]["model"]["count"] == 1
        assert body["data"]["by_kind"]["upload"]["count"] == 1


class TestVerify:
    """GET /library/verify"""

    def test_verify_returns_results(self, client: TestClient, tmp_path: Path):
        # Register a real file, then delete it from disk so verify reports "missing"
        real_file = tmp_path / "ghost.txt"
        real_file.write_bytes(b"boo")
        client.post(
            "/library/register",
            json={
                "kind": "upload",
                "path": str(real_file),
                "workspace_id": WS,
                "name": "ghost.txt",
                "source": "upload",
            },
        )
        real_file.unlink()  # make it missing on disk
        resp = client.get("/library/verify", params={"workspace_id": WS})
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"]["workspace_id"] == WS
        assert body["data"]["total"] == 1
        assert body["data"]["missing"] == 1
        assert body["data"]["results"][0]["status"] == "missing"


class TestScan:
    """POST /library/scan"""

    def test_scan_returns_registered_list(self, client: TestClient):
        resp = client.post(
            "/library/scan",
            json={"workspace_id": WS, "source": "local"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"]["workspace_id"] == WS
        assert "registered" in body["data"]
        assert "total" in body["data"]


class TestSyncCatalog:
    """POST /library/sync-catalog"""

    def test_sync_catalog_returns_registered_list(self, client: TestClient):
        resp = client.post(
            "/library/sync-catalog",
            json={"workspace_id": WS},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"]["workspace_id"] == WS
        assert "registered" in body["data"]
        assert "total" in body["data"]
