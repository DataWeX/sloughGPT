"""Tools Router — everyday tools (writing, translate, rewrite, ...).

Exposes declarative tool metadata and an SSE generation endpoint that
executes a tool through the unified tool registry (prompt + inference)
and streams the result through SSE.
"""

import logging
import threading
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from infrastructure.auth import require_auth_if_enabled
from infrastructure.sse_fallback import sse_error, sse_token
from pydantic import BaseModel, Field
from schemas.common import endpoint, success_response

from domain.infrastructure.cancel_manager import OpType, get_cancel_manager
from domain.tools import get_tools_engine

logger = logging.getLogger("slo.tools")

_tools_engine = get_tools_engine()


class ToolGenerateRequest(BaseModel):
    """Payload for POST /tools/{tool_id}/generate."""

    payload: dict = Field(default_factory=dict)
    max_tokens: int | None = Field(default=None, ge=16, le=4000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class ToolsRouter:
    def __init__(self):
        self.router = APIRouter(prefix="/tools", tags=["tools"])
        self._register_routes()

    def _register_routes(self):
        self.router.add_api_route("", self.list_tools, methods=["GET"])
        self.router.add_api_route(
            "/{tool_id}/generate",
            self.generate_tool,
            methods=["POST"],
        )

    @endpoint("tools.list")
    async def list_tools(
        self,
        request: Request,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """List all available tools with their UI metadata."""
        tools = _tools_engine.list_tools()
        return success_response(data={"tools": tools})

    @endpoint("tools.generate")
    async def generate_tool(
        self,
        tool_id: str,
        req: ToolGenerateRequest,
        request: Request,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> StreamingResponse:
        """Execute a tool through the unified registry and stream the result."""
        corr_id = request.scope.get("correlation_id", "-")
        logger.info(
            "Tools generate corr=%s tool=%s payload_keys=%s",
            corr_id,
            tool_id,
            sorted(req.payload.keys()),
        )

        async def generate() -> AsyncIterator[str]:
            """generate."""
            try:
                result = await _tools_engine.execute(tool_id, req.payload)
            except Exception as e:
                logger.debug("Tool execution failed: %s", e)
                yield sse_error(
                    "tools",
                    "IDLE",
                    "Tool execution failed",
                    code="E_VAL_REQUEST",
                    http_status=400,
                )
                return

            if result.error:
                yield sse_error(
                    "tools",
                    "IDLE",
                    result.error,
                    code="E_VAL_REQUEST",
                    http_status=400,
                )
                return

            mgr = get_cancel_manager()
            cancel_event = threading.Event()
            op_id = mgr.register(
                OpType.INFERENCE,
                f"tools:{tool_id}",
                cancel_fn=lambda: cancel_event.set(),
            )
            mgr.start(op_id)

            try:
                if cancel_event.is_set() or await request.is_disconnected():
                    mgr.finish(op_id)
                    return
                yield sse_token("tools", result.output)
                yield sse_token("tools", "", done=True)
            except Exception as e:
                logger.warning(
                    "Tools stream interrupted tool=%s error=%s",
                    tool_id,
                    e,
                    exc_info=True,
                )
                yield sse_error(
                    "tools",
                    "STREAMING",
                    str(e) or "Generation failed",
                    code="E_INFRA_GENERATION",
                    http_status=500,
                )
            finally:
                mgr.finish(op_id)

        return StreamingResponse(generate(), media_type="text/event-stream")


router = ToolsRouter().router
