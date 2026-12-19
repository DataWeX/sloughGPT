"""
Unified file/artifact registry — per-user/workspace tracking of all files.

Single place to register, list, and resolve every file kind the server manages:
``model``, ``external`` (Just-Cache / external downloads), ``upload`` (user
uploads), ``output`` (model/training outputs), ``shared`` (cross-workspace
shares), and ``data`` (data stores from the codebase).

Every record carries ``user_id`` and ``workspace_id`` so users only see files
in their own workspaces (plus files shared with them). The registry is a
catalog of references — it never moves or owns files. Files stay at their
original paths (ModelStack layers, just-cache downloads, uploaded files).

Composes :mod:`domain.infrastructure._internal.artifact_registry` for
scanning, fingerprinting, and verification — delegates to it rather than
duplicating that logic.

Persistence is per-workspace JSON at
``~/.cache/sloughgpt/file-registry/<workspace_id>.json``, matching the
ModelStack file-backed pattern. No MogDB dependency.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from domain.infrastructure._internal.artifact_registry import _fingerprint as _artifact_fingerprint
from domain.infrastructure._internal.artifact_registry import list_artifacts as artifact_list
from domain.shared import utc_now_iso

logger = logging.getLogger("slo.file_registry")

# ── Paths ──────────────────────────────────────────────────────────────

FILE_REGISTRY_ROOT = Path(
    os.environ.get("SLO_FILE_REGISTRY_DIR", Path.home() / ".cache" / "sloughgpt" / "file-registry")
)

FILE_KINDS = (
    "model",      # .soul files, checkpoints, model weights
    "external",   # Just-Cache / external download artifacts
    "upload",     # user-uploaded files
    "output",     # model/training output artifacts
    "shared",     # files shared between workspaces
    "data",       # data stores from the codebase
)

SOURCE_KINDS = ("upload", "external", "stack", "output", "shared", "local", "catalog")


# ── Record ─────────────────────────────────────────────────────────────


@dataclass
class FileRecord:
    """One tracked file reference."""

    file_id: str
    kind: str
    name: str
    path: str
    size_bytes: int
    user_id: str
    workspace_id: str
    source: str  # "upload" | "external" | "stack" | "output" | "shared" | "local"
    tags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    fingerprint: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    shared_with: list[str] = field(default_factory=list)  # workspace_ids this file is shared with

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_id": self.file_id,
            "kind": self.kind,
            "name": self.name,
            "path": self.path,
            "size_bytes": self.size_bytes,
            "user_id": self.user_id,
            "workspace_id": self.workspace_id,
            "source": self.source,
            "tags": list(self.tags),
            "meta": dict(self.meta),
            "fingerprint": self.fingerprint,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "shared_with": list(self.shared_with),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FileRecord:
        return cls(
            file_id=str(data.get("file_id", "")),
            kind=str(data.get("kind", "")),
            name=str(data.get("name", "")),
            path=str(data.get("path", "")),
            size_bytes=int(data.get("size_bytes", 0)),
            user_id=str(data.get("user_id", "")),
            workspace_id=str(data.get("workspace_id", "")),
            source=str(data.get("source", "local")),
            tags=list(data.get("tags") or []),
            meta=dict(data.get("meta") or {}),
            fingerprint=data.get("fingerprint"),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            shared_with=list(data.get("shared_with") or []),
        )


# ── Registry ───────────────────────────────────────────────────────────


class FileRegistry:
    """Thread-safe per-workspace file registry.

    Records are persisted per-workspace as JSON. A file visible in workspace
    ``W`` is either owned by ``W`` (user_id matches a member of ``W``) or
    shared with ``W`` (in ``shared_with``).
    """

    def __init__(self, registry_root: Path | None = None) -> None:
        self._root = registry_root or FILE_REGISTRY_ROOT
        self._lock = threading.RLock()
        self._workspaces: dict[str, dict[str, FileRecord]] = {}  # workspace_id -> {file_id: record}
        self._by_id: dict[str, FileRecord] = {}  # file_id -> record (global index)
        self._root.mkdir(parents=True, exist_ok=True)
        # Load all persisted workspaces on startup
        for ws_file in self._root.glob("*.json"):
            ws_id = ws_file.stem
            self._workspaces[ws_id] = self._load_workspace(ws_id)
            for record in self._workspaces[ws_id].values():
                self._by_id[record.file_id] = record

    # ── internal ──────────────────────────────────────────────────────

    def _ws_path(self, workspace_id: str) -> Path:
        return self._root / f"{workspace_id}.json"

    def _load_workspace(self, workspace_id: str) -> dict[str, FileRecord]:
        path = self._ws_path(workspace_id)
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text())
            records: dict[str, FileRecord] = {}
            for r in data.get("files", []):
                rec = FileRecord.from_dict(r)
                records[rec.file_id] = rec
            return records
        except Exception as exc:  # noqa: BLE001 — never crash on corrupt store
            logger.warning("FileRegistry load %s: %s", path, exc)
            return {}

    def _save_workspace(self, workspace_id: str) -> None:
        path = self._ws_path(workspace_id)
        records = self._workspaces.get(workspace_id, {})
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {"workspace_id": workspace_id, "files": [r.to_dict() for r in records.values()]},
                    indent=2,
                )
            )
        except Exception as exc:  # noqa: BLE001 — persistence must never break registration
            logger.debug("FileRegistry save %s: %s", path, exc)

    def _new_file_id(self, kind: str, name: str) -> str:
        import uuid

        return f"{kind}:{name}:{uuid.uuid4().hex[:8]}"

    def _fingerprint_path(self, path: Path) -> str | None:
        try:
            magic = ""
            size = 0
            if path.is_file():
                size = path.stat().st_size
                with open(path, "rb") as f:
                    head = f.read(16)
                magic = head.hex()
            return _artifact_fingerprint(path, magic, size)
        except Exception:
            return None

    # ── public API ────────────────────────────────────────────────────

    def register(
        self,
        kind: str,
        path: str | Path,
        *,
        user_id: str,
        workspace_id: str,
        name: str | None = None,
        source: str = "local",
        tags: list[str] | None = None,
        meta: dict[str, Any] | None = None,
        fingerprint: bool = True,
        shared_with: list[str] | None = None,
    ) -> FileRecord:
        """Register a file in a workspace. Returns the created record.

        The file must exist on disk. It is *referenced*, not moved or copied.
        ``source`` describes how the file entered the registry:
        ``upload``, ``external``, ``stack``, ``output``, ``shared``, ``local``.
        """
        if kind not in FILE_KINDS:
            raise ValueError(f"Unknown file kind: {kind!r}")
        if source not in SOURCE_KINDS:
            raise ValueError(f"Unknown source kind: {source!r}")

        fp = Path(path)
        if not fp.exists():
            raise FileNotFoundError(f"Cannot register missing path: {path}")

        try:
            size = fp.stat().st_size
        except OSError:
            size = 0

        fprint = self._fingerprint_path(fp) if fingerprint and fp.is_file() else None

        record = FileRecord(
            file_id=self._new_file_id(kind, fp.name),
            kind=kind,
            name=name or fp.name,
            path=str(fp.resolve()),
            size_bytes=size,
            user_id=user_id,
            workspace_id=workspace_id,
            source=source,
            tags=list(tags or []),
            meta=dict(meta or {}),
            fingerprint=fprint,
            shared_with=list(shared_with or []),
        )

        with self._lock:
            ws_records = self._workspaces.setdefault(workspace_id, {})
            ws_records[record.file_id] = record
            self._by_id[record.file_id] = record
            self._save_workspace(workspace_id)

        logger.info(
            "FileRegistry: registered %s '%s' in workspace %s (user %s)",
            kind, record.name, workspace_id, user_id,
        )
        return record

    def try_register(
        self,
        kind: str,
        path: str | Path,
        *,
        user_id: str,
        workspace_id: str,
        name: str | None = None,
        source: str = "local",
        tags: list[str] | None = None,
        meta: dict[str, Any] | None = None,
        fingerprint: bool = True,
        shared_with: list[str] | None = None,
    ) -> FileRecord | None:
        """Best-effort :meth:`register`. Never raises."""
        try:
            return self.register(
                kind, path, user_id=user_id, workspace_id=workspace_id, name=name,
                source=source, tags=tags, meta=meta, fingerprint=fingerprint,
                shared_with=shared_with,
            )
        except Exception as exc:  # noqa: BLE001 — registration must never break write paths
            logger.debug(
                "FileRegistry registration skipped (%s %s): %s", kind, path, exc
            )
            return None

    def get(self, file_id: str, workspace_id: str | None = None) -> FileRecord | None:
        """Get a record by file_id. If workspace_id given, must be visible there."""
        with self._lock:
            record = self._by_id.get(file_id)
            if record is None:
                return None
            if workspace_id is not None and not self._visible(record, workspace_id):
                return None
            return record

    def list(
        self,
        workspace_id: str,
        *,
        kind: str | None = None,
        user_id: str | None = None,
        source: str | None = None,
        query: str | None = None,
        include_shared: bool = True,
    ) -> list[FileRecord]:
        """List files visible in a workspace.

        Visibility: owned by a member of the workspace, or shared with it.
        """
        with self._lock:
            ws_records = self._workspaces.get(workspace_id, {})
            out: list[FileRecord] = []
            for record in ws_records.values():
                if not self._visible(record, workspace_id):
                    continue
                if kind is not None and record.kind != kind:
                    continue
                if user_id is not None and record.user_id != user_id:
                    continue
                if source is not None and record.source != source:
                    continue
                if query:
                    q = query.lower()
                    if q not in record.name.lower() and q not in record.file_id.lower():
                        continue
                out.append(record)
            out.sort(key=lambda r: r.updated_at, reverse=True)
            return out

    def _visible(self, record: FileRecord, workspace_id: str) -> bool:
        """A record is visible in a workspace if owned there or shared with it."""
        if record.workspace_id == workspace_id:
            return True
        return workspace_id in record.shared_with

    def remove(self, file_id: str, workspace_id: str, *, user_id: str | None = None) -> bool:
        """Remove a file reference. Only the owner or a workspace admin may remove."""
        with self._lock:
            record = self._by_id.get(file_id)
            if record is None:
                return False
            if record.workspace_id != workspace_id and workspace_id not in record.shared_with:
                return False
            if user_id is not None and record.user_id != user_id:
                # Only the owner can remove their own file (admin check happens at API layer)
                return False
            ws_records = self._workspaces.get(record.workspace_id, {})
            ws_records.pop(file_id, None)
            self._by_id.pop(file_id, None)
            self._save_workspace(record.workspace_id)
            # Also remove from shared_with of other workspaces if this was a shared ref
            for ws_id, ws_records2 in self._workspaces.items():
                if ws_id == record.workspace_id:
                    continue
                for fid, rec in list(ws_records2.items()):
                    if fid == file_id:
                        ws_records2.pop(fid, None)
                        self._save_workspace(ws_id)
            return True

    def share(
        self,
        file_id: str,
        from_workspace_id: str,
        to_workspace_id: str,
        *,
        user_id: str,
    ) -> bool:
        """Share a file from one workspace with another."""
        with self._lock:
            record = self._by_id.get(file_id)
            if record is None:
                return False
            if record.workspace_id != from_workspace_id:
                return False
            if record.user_id != user_id:
                return False
            if to_workspace_id not in record.shared_with:
                record.shared_with.append(to_workspace_id)
                record.updated_at = utc_now_iso()
                self._save_workspace(from_workspace_id)
                # Also index it under the target workspace so list() finds it there
                ws_records = self._workspaces.setdefault(to_workspace_id, {})
                ws_records[file_id] = record
                self._save_workspace(to_workspace_id)
            return True

    def verify(self, workspace_id: str, *, kind: str | None = None) -> dict[str, Any]:
        """Verify existence of all tracked files in a workspace."""
        records = self.list(workspace_id, kind=kind)
        results = []
        for record in records:
            path = Path(record.path)
            exists = path.exists()
            size_ok = True
            if exists:
                try:
                    size_ok = path.stat().st_size == record.size_bytes
                except OSError:
                    size_ok = False
            results.append(
                {
                    "file_id": record.file_id,
                    "name": record.name,
                    "path": record.path,
                    "exists": exists,
                    "size_matches": size_ok,
                    "status": "ok" if (exists and size_ok) else ("missing" if not exists else "mismatch"),
                }
            )
        ok = sum(1 for r in results if r["status"] == "ok")
        missing = sum(1 for r in results if r["status"] == "missing")
        mismatch = sum(1 for r in results if r["status"] == "mismatch")
        return {
            "workspace_id": workspace_id,
            "total": len(results),
            "ok": ok,
            "missing": missing,
            "mismatch": mismatch,
            "results": results,
        }

    def stats(self, workspace_id: str) -> dict[str, Any]:
        """Counts and bytes per kind for a workspace."""
        records = self.list(workspace_id)
        by_kind: dict[str, dict[str, int]] = {}
        for record in records:
            entry = by_kind.setdefault(record.kind, {"count": 0, "bytes": 0})
            entry["count"] += 1
            entry["bytes"] += record.size_bytes
        return {
            "workspace_id": workspace_id,
            "total": len(records),
            "by_kind": by_kind,
        }

    # ── integration with ArtifactRegistry ─────────────────────────────

    def scan_workspace_files(
        self,
        workspace_id: str,
        *,
        user_id: str,
        source: str = "local",
        kinds: list[str] | None = None,
    ) -> list[FileRecord]:
        """Scan the filesystem via ArtifactRegistry and register findings.

        Delegates scanning to ArtifactRegistry (which scans repo roots,
        just-cache, datasets, checkpoints, etc.) and registers each found
        artifact as a file record in this workspace. Skips records already
        present (matched by path).
        """
        if kinds is None:
            kinds = ["model", "dataset", "checkpoint", "adapter", "weight", "download"]

        existing_paths = {
            r.path for r in self._workspaces.get(workspace_id, {}).values()
        }

        registered: list[FileRecord] = []
        for kind in kinds:
            try:
                artifacts = artifact_list(kind=kind)
            except Exception as exc:  # noqa: BLE001
                logger.debug("ArtifactRegistry scan failed for kind %s: %s", kind, exc)
                continue
            for artifact in artifacts:
                path = artifact.get("path", "")
                if not path or path in existing_paths:
                    continue
                try:
                    record = self.register(
                        kind=kind,
                        path=path,
                        user_id=user_id,
                        workspace_id=workspace_id,
                        name=artifact.get("name") or artifact.get("id"),
                        source=source,
                        tags=list(artifact.get("tags") or []),
                        meta=dict(artifact.get("meta") or {}),
                        fingerprint=True,
                    )
                    existing_paths.add(path)
                    registered.append(record)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("FileRegistry register skipped for %s: %s", path, exc)
        return registered

    def sync_from_catalog(
        self,
        workspace_id: str,
        *,
        user_id: str,
    ) -> list[FileRecord]:
        """Sync cataloged models from ModelCatalog into this workspace's FileRegistry.

        Reads all entries from :mod:`domain.infrastructure.model_catalog` and
        registers each model's on-disk path as kind ``model``, source ``catalog``.
        Skips entries whose path is already registered or doesn't exist on disk.
        """
        try:
            from domain.infrastructure.model_catalog import get_model_catalog

            catalog = get_model_catalog()
        except Exception as exc:  # noqa: BLE001
            logger.debug("ModelCatalog unavailable for sync: %s", exc)
            return []

        existing_paths = {
            r.path for r in self._workspaces.get(workspace_id, {}).values()
        }

        registered: list[FileRecord] = []
        try:
            entries = catalog.list_all()
        except Exception as exc:  # noqa: BLE001
            logger.debug("ModelCatalog list_all failed: %s", exc)
            return []

        for entry in entries:
            path = entry.get("path") or entry.get("model_id")
            if not path or path in existing_paths:
                continue
            fp = Path(path)
            if not fp.exists():
                continue
            try:
                record = self.register(
                    kind="model",
                    path=fp,
                    user_id=user_id,
                    workspace_id=workspace_id,
                    name=entry.get("model_id") or fp.name,
                    source="catalog",
                    tags=list(entry.get("tags") or []),
                    meta={
                        "catalog_model_id": entry.get("model_id"),
                        "source": entry.get("source"),
                        "format": entry.get("format"),
                        "parameters": entry.get("parameters", 0),
                        "status": entry.get("status"),
                    },
                    fingerprint=True,
                )
                existing_paths.add(path)
                registered.append(record)
            except Exception as exc:  # noqa: BLE001
                logger.debug("FileRegistry catalog sync skipped for %s: %s", path, exc)
        return registered


# ── Module-level singleton ─────────────────────────────────────────────

_registry: FileRegistry | None = None
_registry_lock = threading.Lock()


def get_file_registry(registry_root: Path | None = None) -> FileRegistry:
    """Get (or create) the singleton FileRegistry."""
    global _registry
    if _registry is None:
        with _registry_lock:
            if _registry is None:
                _registry = FileRegistry(registry_root)
    return _registry


def reset_file_registry() -> None:
    """Reset the singleton and clear persisted workspace files (for testing)."""
    global _registry
    with _registry_lock:
        # Clear persisted workspace JSON files regardless of singleton state
        for ws_file in FILE_REGISTRY_ROOT.glob("*.json"):
            ws_file.unlink(missing_ok=True)
        if _registry is not None:
            _registry._workspaces.clear()
            _registry._by_id.clear()
        _registry = None
