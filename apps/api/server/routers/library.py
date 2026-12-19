"""Library API — per-user/workspace tracking of all files.

User-facing name for the FileRegistry domain core. Alex's "My Files" surface:
a catalog of file references across users/workspaces. The registry never moves
or owns files.

Routes:
  GET    /library              list files in a workspace
  POST   /library/register     register a file
  GET    /library/{file_id}    get a file record
  DELETE /library/{file_id}    remove a file reference
  POST   /library/share        share a file with another workspace
  GET    /library/stats        per-workspace counts and bytes
  GET    /library/verify       verify existence of tracked files
  POST   /library/scan         scan filesystem and register findings
  POST   /library/sync-catalog sync cataloged models into workspace
"""

import logging

from fastapi import APIRouter, Depends, Query
from infrastructure.auth import require_auth_if_enabled
from pydantic import BaseModel, Field, field_validator
from schemas.common import classify_and_raise, endpoint, raise_error, success_response

from domain.infrastructure.file_registry import (
    FILE_KINDS,
    SOURCE_KINDS,
    FileRegistry,
    get_file_registry,
)

from ._shared import user_id_from_auth

logger = logging.getLogger("slo.library.router")

_registry: FileRegistry | None = None


def _get_registry() -> FileRegistry:
    global _registry
    if _registry is None:
        _registry = get_file_registry()
    return _registry


# ── Request / response models ──────────────────────────────────────────


class RegisterRequest(BaseModel):
    kind: str = Field(..., description=f"File kind: {', '.join(FILE_KINDS)}")
    path: str = Field(..., min_length=1, description="Absolute filesystem path")
    workspace_id: str = Field(..., min_length=1, description="Workspace to register in")
    name: str | None = Field(None, max_length=255, description="Display name")
    source: str = Field("local", description=f"Source: {', '.join(SOURCE_KINDS)}")
    tags: list[str] = Field(default_factory=list, max_length=20)
    meta: dict = Field(default_factory=dict, description="Arbitrary metadata")
    shared_with: list[str] = Field(default_factory=list, description="Workspace IDs to share with")

    @field_validator("kind")
    @classmethod
    def _validate_kind(cls, v: str) -> str:
        if v not in FILE_KINDS:
            raise ValueError(f"Unknown kind: {v}")
        return v

    @field_validator("source")
    @classmethod
    def _validate_source(cls, v: str) -> str:
        if v not in SOURCE_KINDS:
            raise ValueError(f"Unknown source: {v}")
        return v


class ListFilesQuery(BaseModel):
    workspace_id: str = Field(..., min_length=1)
    kind: str | None = Field(None, description=f"Filter by kind: {', '.join(FILE_KINDS)}")
    source: str | None = Field(None, description=f"Filter by source: {', '.join(SOURCE_KINDS)}")
    query: str | None = Field(None, description="Substring match on name or file_id")
    limit: int = Field(50, ge=1, le=500, description="Max records to return")
    offset: int = Field(0, ge=0, description="Records to skip")

    @field_validator("kind")
    @classmethod
    def _validate_kind(cls, v: str | None) -> str | None:
        if v is not None and v not in FILE_KINDS:
            raise ValueError(f"Unknown kind: {v}")
        return v

    @field_validator("source")
    @classmethod
    def _validate_source(cls, v: str | None) -> str | None:
        if v is not None and v not in SOURCE_KINDS:
            raise ValueError(f"Unknown source: {v}")
        return v


class ShareRequest(BaseModel):
    file_id: str = Field(..., min_length=1)
    from_workspace_id: str = Field(..., min_length=1)
    to_workspace_id: str = Field(..., min_length=1)


class ScanRequest(BaseModel):
    workspace_id: str = Field(..., min_length=1)
    source: str = Field("local", description=f"Source: {', '.join(SOURCE_KINDS)}")
    kinds: list[str] | None = Field(
        None, description=f"Kinds to scan: {', '.join(FILE_KINDS)}"
    )

    @field_validator("source")
    @classmethod
    def _validate_source(cls, v: str) -> str:
        if v not in SOURCE_KINDS:
            raise ValueError(f"Unknown source: {v}")
        return v

    @field_validator("kinds")
    @classmethod
    def _validate_kinds(cls, v: list[str] | None) -> list[str] | None:
        if v is not None:
            for kind in v:
                if kind not in FILE_KINDS:
                    raise ValueError(f"Unknown kind: {kind}")
        return v


class SyncCatalogRequest(BaseModel):
    workspace_id: str = Field(..., min_length=1)


class LibraryRouter:
    def __init__(self):
        self.router = APIRouter(prefix="/library", tags=["library"])
        self._register_routes()

    def _register_routes(self):
        # Static routes MUST be registered before the parameterized /{file_id}
        # route, otherwise GET /library/stats (etc.) is captured by get_file
        # with file_id="stats" and returns 404 "File not found".
        self.router.add_api_route("", self.list_files, methods=["GET"])
        self.router.add_api_route("/register", self.register_file, methods=["POST"])
        self.router.add_api_route("/share", self.share_file, methods=["POST"])
        self.router.add_api_route("/stats", self.stats, methods=["GET"])
        self.router.add_api_route("/verify", self.verify, methods=["GET"])
        self.router.add_api_route("/scan", self.scan, methods=["POST"])
        self.router.add_api_route("/sync-catalog", self.sync_catalog, methods=["POST"])
        self.router.add_api_route("/{file_id}", self.get_file, methods=["GET"])
        self.router.add_api_route("/{file_id}", self.remove_file, methods=["DELETE"])

    # ── List ──────────────────────────────────────────────────────────

    @endpoint("library.list")
    async def list_files(
        self,
        params: ListFilesQuery,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            user_id = user_id_from_auth(auth_user)
            registry = _get_registry()
            records = registry.list(
                params.workspace_id,
                kind=params.kind,
                source=params.source,
                query=params.query,
                include_shared=True,
            )
            visible = [
                r for r in records
                if r.user_id == user_id or params.workspace_id in r.shared_with
            ]
            # Pagination
            total = len(visible)
            page = visible[params.offset : params.offset + params.limit]
            return success_response(
                data=[r.to_dict() for r in page],
                meta={
                    "total": total,
                    "returned": len(page),
                    "offset": params.offset,
                    "limit": params.limit,
                    "workspace_id": params.workspace_id,
                },
            )
        except Exception as e:
            classify_and_raise(e, source="library.list")

    # ── Register ──────────────────────────────────────────────────────

    @endpoint("library.register")
    async def register_file(
        self,
        body: RegisterRequest,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Register a file."""
        try:
            user_id = user_id_from_auth(auth_user)

            registry = _get_registry()
            record = registry.register(
                kind=body.kind,
                path=body.path,
                user_id=user_id,
                workspace_id=body.workspace_id,
                name=body.name,
                source=body.source,
                tags=body.tags,
                meta=body.meta,
                fingerprint=True,
                shared_with=body.shared_with,
            )
            return success_response(data=record.to_dict())
        except Exception as e:
            classify_and_raise(e, source="library.register")

    # ── Get ───────────────────────────────────────────────────────────

    @endpoint("library.get_file")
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
            classify_and_raise(e, source="library.get_file")

    # ── Remove ────────────────────────────────────────────────────────

    @endpoint("library.remove_file")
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
            classify_and_raise(e, source="library.remove_file")

    # ── Share ─────────────────────────────────────────────────────────

    @endpoint("library.share_file")
    async def share_file(
        self,
        body: ShareRequest,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Share a file with another workspace."""
        try:
            user_id = user_id_from_auth(auth_user)

            registry = _get_registry()
            ok = registry.share(
                body.file_id, body.from_workspace_id, body.to_workspace_id,
                user_id=user_id,
            )
            if not ok:
                raise_error(
                    "File not found, not owned by you, or already shared",
                    "E_BAD_REQUEST",
                    status_code=400,
                )
            return success_response(
                data={"shared": True, "to_workspace_id": body.to_workspace_id}
            )
        except Exception as e:
            classify_and_raise(e, source="library.share_file")

    # ── Stats ─────────────────────────────────────────────────────────

    @endpoint("library.stats")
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
            classify_and_raise(e, source="library.stats")

    # ── Verify ────────────────────────────────────────────────────────

    @endpoint("library.verify")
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
            classify_and_raise(e, source="library.verify")

    # ── Scan ────────────────────────────────────────────────────────

    @endpoint("library.scan")
    async def scan(
        self,
        body: ScanRequest,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Scan the filesystem via ArtifactRegistry and register findings."""
        try:
            user_id = user_id_from_auth(auth_user)

            registry = _get_registry()
            kinds = body.kinds or [
                "model", "external", "upload", "output", "shared", "data"
            ]
            registered = registry.scan_workspace_files(
                body.workspace_id, user_id=user_id, source=body.source, kinds=kinds
            )
            return success_response(
                data={
                    "registered": [r.to_dict() for r in registered],
                    "total": len(registered),
                    "workspace_id": body.workspace_id,
                }
            )
        except Exception as e:
            classify_and_raise(e, source="library.scan")

    # ── Sync from catalog ─────────────────────────────────────────────

    @endpoint("library.sync_catalog")
    async def sync_catalog(
        self,
        body: SyncCatalogRequest,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Sync cataloged models from ModelCatalog into this workspace."""
        try:
            user_id = user_id_from_auth(auth_user)

            registry = _get_registry()
            registered = registry.sync_from_catalog(
                body.workspace_id, user_id=user_id
            )
            return success_response(
                data={
                    "registered": [r.to_dict() for r in registered],
                    "total": len(registered),
                    "workspace_id": body.workspace_id,
                }
            )
        except Exception as e:
            classify_and_raise(e, source="library.sync_catalog")


router = LibraryRouter().router
