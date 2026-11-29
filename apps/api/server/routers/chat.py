"""
Chat Router - the prompting surface: stream, regenerate, cancel.

Owns POST /chat (single registration owner — the parity gate fails on any
duplicate path+method). It reads the engine through its port
(`domain.inference.engine.get_chat_engine`) — never by importing the inference
router — so model-readiness gates, enrichment phases and the token stream stay
kernel-owned and identical for every caller (card 13c37a23). Chat reads the
engine's output (tokens + details) as data and shapes the response for the
frontend.

POST /chat STREAMS. That is not a mode and not an option: the engine's one
method yields raw tokens, so streaming is the endpoint's only state. There is
deliberately no POST /chat/stream sibling and no `stream` flag — a second URL
would re-advertise streaming as a choice, which is the exact coupling the port
removed. A caller that wants a complete reply folds the stream at *its* edge:
the web client reads until the `done: true` frame, and the mobile BFF folds
in-process through `handle_chat`.

Session state lives in session.py.
"""

import logging
import threading
import time
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from infrastructure.auth import require_auth_if_enabled
from infrastructure.chat_response_cache import (
    chunk_replay,
    get_chat_response_cache,
    hash_messages,
    set_chat_response_cache,
)
from infrastructure.sse_fallback import sse_error, sse_token
from infrastructure.sse_fallback import sse_event as _sse_event
from schemas.chat import ChatRequest, Message
from schemas.common import classify_and_raise, endpoint, safe_audit_log, success_response

from config import ServerConfig
from domain.inference.engine import TurnEvent, get_chat_engine

logger = logging.getLogger(__name__)

cfg = ServerConfig.from_env()


class ChatRouter:
    def __init__(self):
        self.router = APIRouter(prefix="/chat", tags=["chat"])
        self._init_sse_helpers()
        self._register_routes()

    def _init_sse_helpers(self):
        self._sse_event = _sse_event
        self._sse_token = sse_token
        self._sse_error = sse_error

    def _register_routes(self):
        self.router.add_api_route("", self.stream, methods=["POST"])
        self.router.add_api_route("/{session_id}/regenerate", self.regenerate, methods=["POST"])
        self.router.add_api_route("/{session_id}/cancel", self.cancel, methods=["POST"])
        self.router.add_api_route("/active", self.active_sessions, methods=["GET"])
        self.router.add_api_route("/health", self.health, methods=["GET"])
        self.router.add_api_route("/addons", self.addons, methods=["GET"])

    async def _stream_tokens(
        self,
        request: ChatRequest,
        cancel_event: threading.Event | None = None,
        *,
        regenerate: bool = False,
    ) -> AsyncIterator:
        """The single path: the engine's raw-token stream.

        Streaming is baked in — this is how chat responds, not a mode and not a
        parameter. The engine yields raw ``str`` tokens followed by a final
        ``TurnResult``. POST /chat frames them as they arrive; a caller wanting
        a complete payload folds them at its own edge. Gates and cache
        (readiness/circuit-breaker, KV) live in the
        engine's own domain — ``domain/generate``; chat owns its own state — the
        cancellation registry and conversation history — through the manager's
        public entry.

        ``cancel_event`` is the manager's stop flag for this session, delivered
        by the tracked wrapper that owns the registry; it rides the turn down to
        the provider's token loop. Chat never polls it itself — it only forwards
        the channel it was handed.

        ``regenerate=True`` marks the turn a re-run (server-set only — the
        regenerate route takes no body): every generation stage still runs,
        while the engine skips counting-side post-gen because the original
        turn already recorded it (card 20261120_150317).
        """
        engine = get_chat_engine()
        turn_req = request.to_turn(cancel_event=cancel_event)
        if regenerate:
            turn_req.regenerate = True
        async for item in engine.stream(turn_req):
            yield item

    def _project_turn_event(self, item: TurnEvent) -> list[str]:
        """``TurnEvent`` → SSE TOOL frames — the ONE projection.

        POST /chat and regenerate both ride the engine port, so both project
        the loop's out-of-band events through here — the exact shape
        ``stream-chat-response.ts`` reads (working → executing, complete →
        success, error → error; ``data.tool`` required). Never a token and
        never cached: only prose does (card 20261116_090332 PR-C).
        """
        d = item.data or {}
        tool = str(d.get("name") or d.get("tool") or "")
        if item.kind == "tool_call":
            return [
                self._sse_event(
                    "chat",
                    "TOOL",
                    "working",
                    data={"tool": tool, "args": d.get("args") or {}},
                    message=f"Calling {tool}",
                )
            ]
        ok = bool(d.get("success"))
        return [
            self._sse_event(
                "chat",
                "TOOL",
                "complete" if ok else "error",
                data={
                    "tool": tool,
                    "output": d.get("output") or "",
                    "error": d.get("error") or "",
                    "success": ok,
                },
                message=f"{tool} {'succeeded' if ok else 'failed'}",
            )
        ]

    @endpoint("chat.stream")
    async def stream(
        self,
        request: ChatRequest,
        http_request: Request,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> StreamingResponse:
        """POST /chat — chat's one entry point. Streams, because it is the only state.

        There is no `stream` flag and no /chat/stream sibling: the engine yields
        raw tokens, so this route frames them as they arrive and always has.
        A caller wanting a complete reply folds the stream at its own edge (read
        until the `done: true` frame), which is why the mobile BFF folds
        in-process through ``handle_chat`` instead of asking for a second shape.
        """
        from domain.chat import get_chat_manager

        manager = get_chat_manager()
        session_id = request.session_id or "default"
        messages = [{"role": m.role, "content": m.content} for m in request.messages]

        async def generate():
            _start = time.time()
            _token_count = 0
            # TTFB is worthless here: SSE flushes headers in ~12 ms, long
            # before a token exists. Time the first actual token so the
            # within-run 1.5s..11.6s spread can be attributed at this seam.
            _first_token_ms: float | None = None
            turn_hash = hash_messages(messages)

            # Reconnect replay: the same turn re-POSTs the same messages, so a
            # completed cache for this exact hash replays at zero generation
            # cost. A partial cache is NOT replayed — generation cannot resume
            # mid-stream, and replay-without-done would put the frontend's
            # retry loop into an infinite partial-replay cycle; the retry
            # regenerates instead (card 8125c86e).
            cached = get_chat_response_cache(session_id)
            if cached and cached.get("complete") and cached.get("message_hash") == turn_hash:
                cached_text = "".join(cached.get("tokens", []))
                for chunk in chunk_replay(cached_text):
                    yield self._sse_token("chat", chunk)
                yield self._sse_token(
                    "chat",
                    "",
                    done=True,
                    meta={
                        "usage_tokens": len(cached_text.split()),
                        "cached": True,
                    },
                )
                safe_audit_log(
                    "chat.stream",
                    resource=session_id,
                    detail=f"replay tokens={len(cached_text.split())}",
                )
                return

            collected: list[str] = []
            try:
                async for item in manager.generate_stream_tracked(
                    session_id,
                    messages,
                    lambda stop: self._stream_tokens(request, stop),
                    text_of=lambda resp: resp.text,
                ):
                    if await http_request.is_disconnected():
                        # Cache partial for a possible reconnect, then stop the
                        # turn — the model must not keep generating for a
                        # client that is gone (the old path set the cancel
                        # event here; cancel_session is its public twin).
                        set_chat_response_cache(
                            session_id,
                            {
                                "tokens": collected,
                                "complete": False,
                                "message_hash": turn_hash,
                            },
                        )
                        manager.cancel_session(session_id)
                        return
                    if isinstance(item, str):
                        if item:
                            if _first_token_ms is None:
                                _first_token_ms = round((time.time() - _start) * 1000, 1)
                            collected.append(item)
                            _token_count += 1
                            yield self._sse_token("chat", item)
                    elif isinstance(item, TurnEvent):
                        # Out-of-band tool event from the loop behind the
                        # engine port (card 20261116_090332): one shared
                        # projection with regenerate. Never a token and
                        # never enters the cache: only prose does.
                        for frame in self._project_turn_event(item):
                            yield frame
                    else:
                        # Final TurnResult: close the stream. The engine computes
                        # usage/timing/finish on it, so surface them here — that
                        # detail is the point of the port, and folding callers
                        # read it off this frame.
                        # Cache BEFORE yielding done: if the done frame is lost
                        # to a disconnect, the reconnect still gets the full
                        # answer replayed instead of paying for regeneration.
                        set_chat_response_cache(
                            session_id,
                            {
                                "tokens": collected,
                                "complete": True,
                                "message_hash": turn_hash,
                            },
                        )
                        if item.consciousness:
                            yield self._sse_event(
                                "chat",
                                "CONSCIOUSNESS",
                                "complete",
                                data=item.consciousness,
                                message="Reflection updated",
                            )
                        if item.memory:
                            yield self._sse_event(
                                "chat",
                                "MEMORY",
                                "success",
                                data=item.memory,
                                message="New fact remembered",
                            )
                        yield self._sse_token(
                            "chat",
                            "",
                            done=True,
                            meta={
                                "usage_tokens": item.usage,
                                "model": item.model,
                                "finish_reason": item.finish_reason,
                                "elapsed_ms": item.elapsed_ms,
                                "first_token_ms": _first_token_ms,
                            },
                        )
                _elapsed_ms = round((time.time() - _start) * 1000)
                safe_audit_log(
                    "chat.stream",
                    resource=session_id,
                    detail=(
                        f"tokens={_token_count} elapsed={_elapsed_ms}ms "
                        f"first_token={_first_token_ms}ms"
                    ),
                )
            except GeneratorExit:
                # Client vanished between frames: keep what was generated so
                # the reconnect can resume from cache.
                set_chat_response_cache(
                    session_id,
                    {
                        "tokens": collected,
                        "complete": False,
                        "message_hash": turn_hash,
                    },
                )
                raise
            except Exception as e:
                logger.error("Chat stream error: %s", e, exc_info=True)
                yield self._sse_error("chat", "STREAM", str(e))

        return StreamingResponse(generate(), media_type="text/event-stream")

    @endpoint("chat.regenerate")
    async def regenerate(
        self,
        session_id: str,
        request: Request,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> StreamingResponse:
        """Regenerate last assistant response for a session.

        Rides the SAME engine port as POST /chat (card 20261120_150317):
        the stored context translates through ChatRequest → to_turn with
        ``regenerate=True`` (server-set — the route takes no body), so a
        re-run gets model-readiness gates, context/RAG enrichment and the
        agentic loop exactly like a fresh turn, and projects TOOL frames
        through the one projection. Counting-side post-gen is skipped at
        the engine (the original turn already recorded it), history is not
        re-stored, and the response cache is untouched — a re-run must
        re-generate, never replay the answer it is replacing.
        """
        try:
            from domain.chat import get_chat_manager

            manager = get_chat_manager()

            async def generate() -> AsyncIterator[str]:
                _start = time.time()
                _token_count = 0
                try:
                    from domain.infrastructure.session_core import SessionCore

                    msgs = SessionCore.get_messages(session_id)
                    if not msgs:
                        yield self._sse_error(
                            "chat",
                            "REGENERATE",
                            "No session context found",
                            code="E_VAL_REQUEST",
                            http_status=400,
                        )
                        return

                    from domain.models import get_provider

                    provider = get_provider("default")
                    if provider is None:
                        yield self._sse_error(
                            "chat",
                            "REGENERATE",
                            "Model not loaded",
                            code="E_INFRA_REGISTRY",
                            http_status=503,
                        )
                        return

                    # Stored context → wire contract → engine domain: the
                    # SAME translation POST /chat uses; regenerate's recount
                    # semantics are marked on the turn inside _stream_tokens.
                    chat_req = ChatRequest(
                        messages=[Message(role=m["role"], content=m["content"]) for m in msgs],
                        session_id=session_id,
                    )

                    yield self._sse_event(
                        "chat", "REGENERATE", "thinking", data={}, message="Regenerating..."
                    )

                    async for item in manager.stream_tracked(
                        session_id,
                        lambda stop: self._stream_tokens(chat_req, stop, regenerate=True),
                    ):
                        if await request.is_disconnected():
                            return
                        if isinstance(item, str):
                            if item:
                                _token_count += 1
                                yield self._sse_token("chat", item)
                        elif isinstance(item, TurnEvent):
                            # The Phase 2 journey on a re-run: same TOOL
                            # projection as POST /chat (one seam).
                            for frame in self._project_turn_event(item):
                                yield frame
                        else:
                            # Final TurnResult — usage/details the engine
                            # computed, surfaced exactly like POST /chat.
                            yield self._sse_token(
                                "chat",
                                "",
                                done=True,
                                meta={
                                    "usage_tokens": item.usage,
                                    "model": item.model,
                                    "finish_reason": item.finish_reason,
                                    "elapsed_ms": item.elapsed_ms,
                                },
                            )
                    _elapsed_ms = round((time.time() - _start) * 1000)
                    safe_audit_log(
                        "chat.regenerate",
                        resource=session_id,
                        detail=f"tokens={_token_count} elapsed={_elapsed_ms}ms",
                    )
                except Exception as e:
                    logger.error("Regenerate error: %s", e, exc_info=True)
                    yield self._sse_error("chat", "REGENERATE", str(e))

            return StreamingResponse(generate(), media_type="text/event-stream")
        except Exception as e:
            classify_and_raise(e, source="chat.regenerate")

    @endpoint("chat.cancel")
    async def cancel(
        self,
        session_id: str,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Cancel in-flight operations for a session."""
        try:
            from domain.chat import get_chat_manager

            manager = get_chat_manager()
            cancelled = manager.cancel_session(session_id)
            return success_response(data={"cancelled": cancelled})
        except Exception as e:
            classify_and_raise(e, source="chat.cancel")

    @endpoint("chat.active_sessions")
    async def active_sessions(
        self,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """List sessions with in-flight operations."""
        try:
            from domain.chat import get_chat_manager

            manager = get_chat_manager()
            sessions = manager.active_sessions()
            return success_response(data={"sessions": sessions})
        except Exception as e:
            classify_and_raise(e, source="chat.active_sessions")

    @endpoint("chat.health")
    async def health(self) -> dict:
        """Check chat provider availability."""
        try:
            from domain.chat import get_chat_manager

            manager = get_chat_manager()
            info = manager.health()
            return success_response(data=info)
        except Exception as e:
            classify_and_raise(e, source="chat.health")

    @endpoint("chat.addons")
    async def addons(self) -> dict:
        """List chat processors and capabilities."""
        try:
            from domain.chat import get_chat_manager

            manager = get_chat_manager()
            info = manager.addons()
            return success_response(data=info)
        except Exception as e:
            classify_and_raise(e, source="chat.addons")


router = ChatRouter().router
