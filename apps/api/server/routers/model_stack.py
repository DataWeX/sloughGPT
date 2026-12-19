"""ModelStack — one-time model + overlay stacks (knowledge/dataset/cache)."""

import logging
from pathlib import Path

from fastapi import APIRouter, Depends
from infrastructure.auth import require_auth_if_enabled
from schemas.common import classify_and_raise, endpoint, raise_error, success_response

from domain.infrastructure.file_registry import get_file_registry
from domain.infrastructure.model_stack import (
    ModelBase,
    ModelStack,
    STACK_PATH,
    StackLayer,
)
from domain.training import get_cache_root

logger = logging.getLogger(__name__)

# In-memory singleton per process; persisted to STACK_PATH.
_stack: ModelStack | None = None


def _get_stack() -> ModelStack | None:
    """Return the in-memory stack, loading from disk on first access.

    Never creates a dummy base — a stack file existing is explicit user
    intent; absence means no stack has been configured yet.
    """
    global _stack
    if _stack is None:
        _stack = ModelStack.load(STACK_PATH)
    return _stack


def _empty_stack_dict() -> dict:
    return {"base": None, "layers": []}


class ModelStackRouter:
    def __init__(self):
        self.router = APIRouter(prefix="/model-stack", tags=["model-stack"])
        self._register_routes()

    def _register_routes(self):
        self.router.add_api_route("", self.get_stack, methods=["GET"])
        self.router.add_api_route("/base", self.set_base, methods=["POST"])
        self.router.add_api_route("/push", self.push_layer, methods=["POST"])
        self.router.add_api_route("/{name}", self.remove_layer, methods=["DELETE"])
        self.router.add_api_route("/clear", self.clear_layers, methods=["POST"])

    @endpoint("model_stack.get_stack")
    async def get_stack(self) -> dict:
        try:
            stack = _get_stack()
            if stack is None:
                return success_response(data=_empty_stack_dict())
            return success_response(data=stack.to_dict())
        except Exception as e:
            classify_and_raise(e, source="model_stack.get_stack")

    @endpoint("model_stack.set_base")
    async def set_base(
        self, payload: dict, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        """Set one-time base model. File is chmod 444 and never deleted."""
        try:
            model_id = payload.get("model_id") or payload.get("name") or "base"
            path = Path(payload.get("path") or payload.get("model_path") or "")
            if not path:
                from domain.shared import find_repo_root

                path = find_repo_root() / "models" / f"{model_id}.soul"
            base = ModelBase(model_id=model_id, path=path, sha256=payload.get("sha256"))
            global _stack
            # Preserve existing layers when swapping base
            existing = _get_stack()
            layers = existing._layers if existing else []
            _stack = ModelStack.load_or_create(STACK_PATH, base)
            for l in layers:
                try:
                    _stack.push(l)
                except Exception:
                    pass
            # Register the base model in the per-workspace file registry
            try:
                uid = str(auth_user.get("sub", "") or "")
                ws_id = payload.get("workspace_id", "")
                if uid and path.exists():
                    get_file_registry().register(
                        kind="model",
                        path=path,
                        user_id=uid,
                        workspace_id=ws_id,
                        name=model_id,
                        source="stack",
                        meta={"model_id": model_id, "sha256": payload.get("sha256")},
                    )
            except Exception as e:  # noqa: BLE001 — registry must never break base set
                logger.debug("FileRegistry base registration skipped: %s", e)
            return success_response(data=_stack.to_dict())
        except Exception as e:
            classify_and_raise(e, source="model_stack.set_base")

    @endpoint("model_stack.push_layer")
    async def push_layer(
        self, payload: dict, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        """Push a knowledge/dataset/cache layer. Body: {kind, name, path, workspace_id}."""
        try:
            # A missing required body field is a validation failure (422), not
            # a missing resource: indexing the untyped dict raised KeyError,
            # which classify_and_raise reported as 404 E_NOT_FOUND — the
            # client was told the URL did not exist when the BODY was
            # malformed (card 3bd79e78 BUG 2).
            missing = [k for k in ("name", "path") if not payload.get(k)]
            if missing:
                raise_error(
                    f"Missing required field(s): {', '.join(missing)}",
                    "E_VALIDATION",
                    status_code=422,
                    details={"missing": missing},
                )
            stack = _get_stack()
            if stack is None:
                raise_error(
                    "No base model set — call POST /model-stack/base first",
                    "E_PRECONDITION",
                    status_code=422,
                )
            kind = payload.get("kind", "knowledge")
            name = payload["name"]
            path = Path(payload["path"])
            # Resolve cache-relative paths: if name exists in cache, use that
            if not path.exists():
                cand = get_cache_root() / name
                if cand.exists():
                    path = cand
            layer = StackLayer(
                kind=kind, name=name, path=path, workspace_id=payload.get("workspace_id", "")
            )
            stack.push(layer)
            # Register the layer in the per-workspace file registry
            try:
                uid = str(auth_user.get("sub", "") or "")
                ws_id = payload.get("workspace_id", "")
                if uid and path.exists():
                    fr_kind = "data" if kind in ("knowledge", "dataset") else "external"
                    get_file_registry().register(
                        kind=fr_kind,
                        path=path,
                        user_id=uid,
                        workspace_id=ws_id,
                        name=name,
                        source="stack",
                        tags=[kind],
                        meta={"stack_kind": kind, "workspace_id": ws_id},
                    )
            except Exception as e:  # noqa: BLE001 — registry must never break push
                logger.debug("FileRegistry layer registration skipped: %s", e)
            return success_response(data=stack.to_dict())
        except Exception as e:
            classify_and_raise(e, source="model_stack.push_layer")

    @endpoint("model_stack.remove_layer")
    async def remove_layer(self, name: str) -> dict:
        try:
            stack = _get_stack()
            if stack is None:
                return success_response(
                    data={"removed": False, "stack": _empty_stack_dict()}
                )
            ok = stack.remove(name)
            return success_response(data={"removed": ok, "stack": stack.to_dict()})
        except Exception as e:
            classify_and_raise(e, source="model_stack.remove_layer")

    @endpoint("model_stack.clear_layers")
    async def clear_layers(self, payload: dict | None = None) -> dict:
        try:
            stack = _get_stack()
            if stack is None:
                return success_response(
                    data={"cleared": 0, "stack": _empty_stack_dict()}
                )
            kind = (payload or {}).get("kind")
            n = stack.clear(kind)
            return success_response(data={"cleared": n, "stack": stack.to_dict()})
        except Exception as e:
            classify_and_raise(e, source="model_stack.clear_layers")


router = ModelStackRouter().router
