"""FileRegistry API — per-user/workspace tracking of all files.

Single source of truth for file references across users/workspaces.
The registry is a catalog of references — it never moves or owns files.

Routes:
  GET    /file-registry              list files in a workspace
  POST   /file-registry/register     register a file
  GET    /file-registry/{file_id}    get a file record
  DELETE /file-registry/{file_id}    remove a file reference
  POST   /file-registry/share        share a file with another workspace
  GET    /file-registry/stats        per-workspace counts and bytes
  GET    /file-registry/verify       verify existence of tracked files
  POST   /file-registry/scan         scan filesystem and register findings
  POST   /file-registry/sync-catalog sync cataloged models into workspace
"""

import logging

from fastapi import APIRouter, Depends, Query
from infrastructure.auth import require_auth_if_enabled
from schemas.common import classify_and_raise, endpoint, raise_error, success_response

from domain.infrastructure.file_registry import (
    FILE_KINDS,
    SOURCE_KINDS,
    FileRegistry,
    get_file_registry,
)

from ._shared import require_fields, require_valid, user_id_from_auth

logger = logging.getLogger("slo.file_registry.router")

_registry: FileRegistry | None = None


def _get_registry() -> FileRegistry:
    global _registry
    if _registry is None:
        _registry = get_file_registry()
    return _registry


class FileRegistryRouter:
    def __init__(self):
        self.router = APIRouter(prefix="/file-registry", tags=["file-registry"])
        self._register_routes()

    def _register_routes(self):
        self.router.add_api_route("", self.list_files, methods=["GET"])
        self.router.add_api_route("/register", self.register_file, methods=["POST"])
        self.router.add_api_route("/{file_id}", self.get_file, methods=["GET"])
        self.router.add_api_route("/{file_id}", self.remove_file, methods=["DELETE"])
        self.router.add_api_route("/share", self.share_file, methods=["POST"])
        self.router.add_api_route("/stats", self.stats, methods=["GET"])
        self.router.add_api_route("/verify", self.verify, methods=["GET"])
        self.router.add_api_route("/scan", self.scan, methods=["POST"])
        self.router.add_api_route("/sync-catalog", self.sync_catalog, methods=["POST"])

    # ── List ──────────────────────────────────────────────────────────

    @endpoint("file_registry.list")
    async def list_files(
        self,
        workspace_id: str = Query(..., description="Workspace to list files for"),
        kind: str | None = Query(None, description=f"Filter by kind: {', '.join(FILE_KINDS)}"),
        source: str | None = Query(None, description=f"Filter by source: {', '.join(SOURCE_KINDS)}"),
        query: str | None = Query(None, description="Substring match on name or file_id"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            user_id = user_id_from_auth(auth_user)
            registry = _get_registry()
            records = registry.list(
                workspace_id,
                kind=kind,
                source=source,
                query=query,
                include_shared=True,
            )
            visible = [
                r for r in records
                if r.user_id == user_id or workspace_id in r.shared_with
            ]
            return success_response(
                data=[r.to_dict() for r in visible],
                meta={"total": len(visible), "workspace_id": workspace_id},
            )
        except Exception as e:
            classify_and_raise(e, source="file_registry.list")

    # ── Register ──────────────────────────────────────────────────────

    @endpoint("file_registry.register")
    async def register_file(
        self,
        payload: dict,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Register a file.

        Body: {kind, path, workspace_id, name?, source?, tags?, meta?, shared_with?}
        """
        try:
            user_id = user_id_from_auth(auth_user)
            require_fields(payload, ["kind", "path", "workspace_id"])
            kind = payload.get("kind")
            path = payload.get("path")
            workspace_id = payload.get("workspace_id")
            require_valid(kind, list(FILE_KINDS), "kind")

            registry = _get_registry()
            record = registry.register(
                kind=kind,
                path=path,
                user_id=user_id,
                workspace_id=workspace_id,
                name=payload.get("name"),
                source=payload.get("source", "local"),
                tags=payload.get("tags") or [],
                meta=payload.get("meta") or {},
                fingerprint=True,
                shared_with=payload.get("shared_with") or [],
            )
            return success_response(data=record.to_dict())
        except Exception as e:
            classify_and_raise(e, source="file_registry.register")

    # ── Get ───────────────────────────────────────────────────────────

    @endpoint("file_registry.get_file")
    async def get_file(
        self,
        file_id: str,
        workspace_id: str = Query(..., description="Workspace the file is visible in"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            user_id_from_auth(auth_user)
            registry = _get_registry()
            record = registry.get(file_id, workspace_id=workspace_id)
            if record is None:
                raise_error("File not found", "E_NOT_FOUND", status_code=404)
            return success_response(data=record.to_dict())
        except Exception as e:
            classify_and_raise(e, source="file_registry.get_file")

    # ── Remove ────────────────────────────────────────────────────────

    @endpoint("file_registry.remove_file")
    async def remove_file(
        self,
        file_id: str,
        workspace_id: str = Query(..., description="Workspace the file belongs to"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            user_id = user_id_from_auth(auth_user)
            registry = _get_registry()
            ok = registry.remove(file_id, workspace_id, user_id=user_id)
            if not ok:
                raise_error(
                    "File not found or not owned by you in this workspace",
                    "E_NOT_FOUND",
                    status_code=404,
                )
            return success_response(data={"removed": True})
        except Exception as e:
            classify_and_raise(e, source="file_registry.remove_file")

    # ── Share ─────────────────────────────────────────────────────────

    @endpoint("file_registry.share_file")
    async def share_file(
        self,
        payload: dict,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Share a file with another workspace.

        Body: {file_id, from_workspace_id, to_workspace_id}
        """
        try:
            user_id = user_id_from_auth(auth_user)
            require_fields(payload, ["file_id", "from_workspace_id", "to_workspace_id"])
            file_id = payload.get("file_id")
            from_ws = payload.get("from_workspace_id")
            to_ws = payload.get("to_workspace_id")

            registry = _get_registry()
            ok = registry.share(file_id, from_ws, to_ws, user_id=user_id)
            if not ok:
                raise_error(
                    "File not found, not owned by you, or already shared",
                    "E_BAD_REQUEST",
                    status_code=400,
                )
            return success_response(data={"shared": True, "to_workspace_id": to_ws})
        except Exception as e:
            classify_and_raise(e, source="file_registry.share_file")

    # ── Stats ─────────────────────────────────────────────────────────

    @endpoint("file_registry.stats")
    async def stats(
        self,
        workspace_id: str = Query(..., description="Workspace"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            user_id_from_auth(auth_user)
            registry = _get_registry()
            return success_response(data=registry.stats(workspace_id))
        except Exception as e:
            classify_and_raise(e, source="file_registry.stats")

    # ── Verify ────────────────────────────────────────────────────────

    @endpoint("file_registry.verify")
    async def verify(
        self,
        workspace_id: str = Query(..., description="Workspace"),
        kind: str | None = Query(None, description=f"Filter by kind: {', '.join(FILE_KINDS)}"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            user_id_from_auth(auth_user)
            registry = _get_registry()
            return success_response(data=registry.verify(workspace_id, kind=kind))
        except Exception as e:
            classify_and_raise(e, source="file_registry.verify")

    # ── Scan ────────────────────────────────────────────────────────

    @endpoint("file_registry.scan")
    async def scan(
        self,
        payload: dict | None = None,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Scan the filesystem via ArtifactRegistry and register findings.

        Body: {workspace_id, user_id?, source?, kinds?}
        """
        try:
            user_id = user_id_from_auth(auth_user)
            payload = payload or {}
            require_fields(payload, ["workspace_id"])
            workspace_id = payload.get("workspace_id")

            registry = _get_registry()
            kinds = payload.get("kinds") or [
                "model", "external", "upload", "output", "shared", "data"
            ]
            source = payload.get("source", "local")

            registered = registry.scan_workspace_files(
                workspace_id, user_id=user_id, source=source, kinds=kinds
            )
            return success_response(
                data={
                    "registered": [r.to_dict() for r in registered],
                    "total": len(registered),
                    "workspace_id": workspace_id,
                }
            )
        except Exception as e:
            classify_and_raise(e, source="file_registry.scan")

    # ── Sync from catalog ─────────────────────────────────────────────

    @endpoint("file_registry.sync_catalog")
    async def sync_catalog(
        self,
        payload: dict | None = None,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Sync cataloged models from ModelCatalog into this workspace.

        Body: {workspace_id, user_id?}
        """
        try:
            user_id = user_id_from_auth(auth_user)
            payload = payload or {}
            require_fields(payload, ["workspace_id"])
            workspace_id = payload.get("workspace_id")

            registry = _get_registry()
            registered = registry.sync_from_catalog(workspace_id, user_id=user_id)
            return success_response(
                data={
                    "registered": [r.to_dict() for r in registered],
                    "total": len(registered),
                    "workspace_id": workspace_id,
                }
            )
        except Exception as e:
            classify_and_raise(e, source="file_registry.sync_catalog")


router = FileRegistryRouter().router
