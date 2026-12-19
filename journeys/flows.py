"""Declarative registry of the UX_FLOWS user journeys.

Every flow links to its spec heading in docs/UX_FLOWS.md (Flow.spec) — the
registry-integrity tests in tests/test_ux_flows_library.py fail the build if a
spec heading is renamed or a flow loses its link.

Traceability: each Flow additionally records *where it lives* — `impl` paths,
asserting `tests`, `features` (UX_FLOWS headings it exercises) and `owner` —
so a journey can be mapped down to code and evidence. Web flows keep the live
browser sweep (`FLOWS`, `build()` steps); `MOBILE_FLOWS` are in-code journeys
(no device) with two evidence layers: jest suites against mocked transports
and, for the API legs, in-process vertical tests in
`tests/test_journeys_vertical.py` (FastAPI TestClient → real handlers).
`scripts/journey_report.py` prints the per-journey link + test status.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from journeys.steps import (
    s_any_text,
    s_click,
    s_exists,
    s_fill,
    s_goto,
    s_send,
    s_wait,
)


@dataclass
class Flow:
    id: str
    label: str
    url: str
    spec: str
    build: Callable[[], list]
    surface: str = "web"  # "web" | "mobile"
    features: tuple[str, ...] = ()  # UX_FLOWS headings exercised
    impl: tuple[str, ...] = ()  # repo-relative implementation paths
    tests: tuple[str, ...] = ()  # repo-relative asserting test files
    owner: str = ""


def flow_home() -> Flow:
    def build():
        return [s_goto("/"), s_wait("Teach me"), s_wait("Chat")]

    return Flow(
        "0-home",
        "Home screen + sidebar",
        "/",
        "## Navigation & Layout (Plain English)",
        build,
    )


def flow_talk() -> Flow:
    def build():
        # Voice mode auto-starts listening, and the engine picks a recognizer
        # at runtime: Web Speech API where present, server transcription
        # otherwise. A runner box without a microphone ends in a plain-language
        # notice instead of listening. Both ends are honest; assert either,
        # never the specific copy of one branch (the old step waited on
        # "Speech recognition not supported", which the engine stopped
        # emitting when it gained server-transcription failover).
        return [
            s_goto("/chat?mode=talk", verify="Chat"),
            s_exists('button[aria-label="Exit voice mode"]', "voice mode open"),
            s_any_text(("Speak naturally...", "Microphone access denied"), timeout=20),
        ]

    return Flow("7-talk", "Talk Out Loud", "/chat?mode=talk", "### 7. Talk Out Loud", build)


def flow_training() -> Flow:
    def build():
        return [
            s_goto("/training", verify="Teach"),
            s_wait("Pick your data"),
            s_wait("Next: Configure"),
            s_click("Next: Configure", optional=True),
        ]

    return Flow(
        "12-training",
        "Train My AI (3-click)",
        "/training",
        "### Training: 3-Click Flow",
        build,
    )


def flow_chat() -> Flow:
    def build():
        steps = [s_goto("/chat", verify="Chat")]
        steps.append(s_send("What was that recipe we talked about yesterday?"))
        return steps

    return Flow(
        "1-chat",
        "Chat That Remembers Me",
        "/chat",
        "### 1. Chat That Remembers Me",
        build,
        features=("### 1. Chat That Remembers Me",),
        impl=(
            "apps/web/features/chat/ChatPage.tsx",
            "apps/web/features/chat/hooks/useChatPageController.ts",
        ),
        tests=("apps/web/app/(app)/chat/page.test.tsx",),
        owner="web lane",
    )


def flow_agents_loop() -> Flow:
    def build():
        # Two honest ends: with a model serving, the run settles into a
        # Result; without one, the panel says so in plain language. Assert
        # either branch, never specific model output.
        return [
            s_goto("/agents", verify="Agents"),
            s_wait("Agent Loop"),
            s_fill("#agent-loop-task", "Search the web for the latest Python release"),
            s_click("Run agent"),
            s_any_text(("Result", "No AI model is running yet."), timeout=90),
        ]

    return Flow(
        "13-agents-loop",
        "Watch the Factory — Agent Loop",
        "/agents",
        "### Watch the Factory — ux/agents",
        build,
        features=("### Watch the Factory — ux/agents",),
        impl=(
            "apps/web/app/(app)/agents/agents-loop-card.tsx",
            "apps/web/app/(app)/agents/useAgentLoopRun.ts",
            "apps/web/app/(app)/agents/agents-loop-frames.ts",
            "apps/api/server/routers/agents.py",
        ),
        tests=(
            "apps/web/app/(app)/agents/agents-loop-frames.test.ts",
            "apps/web/app/(app)/agents/useAgentLoopRun.test.tsx",
            "tests/server/test_agents_router.py",
        ),
        owner="web lane",
    )


def flow_embeddings() -> Flow:
    def build():
        return [
            s_goto("/knowledge", verify="Knowledge"),
            s_wait("Embedder"),
            s_click("Train"),
            s_any_text(("Trained", "Not trained")),
        ]

    return Flow(
        "15-embeddings",
        "Knowledge Embedder",
        "/knowledge",
        "### Knowledge Embedder — ux/embeddings",
        build,
        features=("### Knowledge Embedder — ux/embeddings",),
        impl=(
            "apps/web/components/knowledge/KnowledgeIntelligenceCard.tsx",
            "apps/web/lib/knowledge-controller.ts",
            "apps/api/server/routers/kb.py",
        ),
        tests=(
            "apps/web/components/knowledge/KnowledgeIntelligenceCard.test.tsx",
            "apps/web/app/(app)/knowledge/page.test.tsx",
        ),
        owner="web lane",
    )


def flow_files() -> Flow:
    def build():
        return [
            s_goto("/knowledge", verify="Knowledge"),
            s_wait("Bring your files"),
            s_click("Import"),
            s_any_text(("Imported", "Ready to train")),
        ]

    return Flow(
        "16-files",
        "My Files / Bring your files",
        "/knowledge",
        "## Navigation & Layout (Plain English)",
        build,
        features=("## Navigation & Layout (Plain English)",),
        impl=(
            "apps/api/server/routers/library.py",
            "apps/web/app/(app)/files/page.tsx",
            "domain/infrastructure/_internal/file_registry.py",
        ),
        tests=(
            "tests/domain/infrastructure/test_file_registry.py",
            "apps/web/app/(app)/files/page.test.tsx",
        ),
        owner="web lane",
    )


def flow_knowledge_graph() -> Flow:
    def build():
        return [
            s_goto("/knowledge", verify="Knowledge"),
            s_wait("Manage facts the AI remembers"),
        ]

    return Flow(
        "17-knowledge-graph",
        "Knowledge Graph / Code Map",
        "/knowledge",
        "### Knowledge Embedder — ux/embeddings",
        build,
        features=("### Knowledge Embedder — ux/embeddings",),
        impl=(
            "apps/api/server/routers/knowledge.py",
            "apps/web/app/(app)/knowledge/page.tsx",
            "domain/knowledge/_internal/knowledge_graph.py",
        ),
        tests=(
            "tests/domain/knowledge/test_knowledge_graph.py",
            "apps/web/app/(app)/knowledge/page.test.tsx",
        ),
        owner="web lane",
    )


FLOWS: list[Flow] = [
    flow_home(),
    flow_chat(),
    flow_talk(),
    flow_training(),
    flow_agents_loop(),
    flow_embeddings(),
    flow_files(),
    flow_knowledge_graph(),
]

_BY_ID = {f.id: f for f in FLOWS}


def _mobile_flow(
    flow_id: str,
    label: str,
    spec: str,
    features: tuple[str, ...],
    impl: tuple[str, ...],
    tests: tuple[str, ...],
    owner: str = "mobile lane",
) -> Flow:
    """In-code mobile journey — no live URL; asserted by its jest suite."""

    def build():
        return []

    return Flow(
        flow_id,
        label,
        "",
        spec,
        build,
        surface="mobile",
        features=features,
        impl=impl,
        tests=tests,
        owner=owner,
    )


MOBILE_FLOWS: list[Flow] = [
    _mobile_flow(
        "m1-organize",
        "Mobile: Organize My Conversations",
        "### Mobile: Organize My Conversations",
        ("### Mobile: Organize My Conversations",),
        (
            "apps/mobile/src/components/ChatDrawer.tsx",
            "apps/mobile/src/services/folders.ts",
            "apps/mobile/src/stores/chat-store.ts",
        ),
        (
            "apps/mobile/src/components/__tests__/journeys/session-organization.test.tsx",
            "apps/mobile/src/services/__tests__/folders.test.ts",
            "tests/test_journeys_vertical.py",
        ),
    ),
    _mobile_flow(
        "m2-context",
        "Mobile: See What the AI Sees",
        "### Mobile: See What the AI Sees",
        ("### Mobile: See What the AI Sees",),
        (
            "apps/mobile/src/components/ContextInjectionBar.tsx",
            "apps/mobile/src/components/ContextWindowViewer.tsx",
            "apps/mobile/src/services/context-items.ts",
        ),
        (
            "apps/mobile/src/components/__tests__/journeys/context-window.test.tsx",
            "apps/mobile/src/components/__tests__/ContextWindowViewer.test.tsx",
            "tests/test_journeys_vertical.py",
        ),
    ),
    _mobile_flow(
        "m3-branch",
        "Mobile: Branch a Conversation",
        "### Mobile: Branch a Conversation",
        ("### Mobile: Branch a Conversation",),
        (
            "apps/mobile/src/stores/chat-store.ts",
            "apps/mobile/src/components/MessageBubble.tsx",
            "apps/mobile/src/components/ChatBottomSheets.tsx",
            "apps/api/server/routers/inference.py",
        ),
        (
            "apps/mobile/src/components/__tests__/journeys/conversation-branch.test.tsx",
            "tests/server/test_session_branch.py",
        ),
    ),
    _mobile_flow(
        "m4-notes",
        "Mobile: Annotate a Message",
        "### Mobile: Annotate a Message",
        ("### Mobile: Annotate a Message",),
        (
            "apps/mobile/src/services/message-notes.ts",
            "apps/mobile/src/stores/chat-store.ts",
            "apps/mobile/src/components/MessageBubble.tsx",
            "domain/infrastructure/_internal/session_core.py",
        ),
        (
            "apps/mobile/src/components/__tests__/journeys/message-notes.test.tsx",
            "tests/server/test_session_id_passthrough.py",
        ),
    ),
]

ALL_FLOWS: list[Flow] = [*FLOWS, *MOBILE_FLOWS]
_ALL_BY_ID = {f.id: f for f in ALL_FLOWS}


def get_flow(flow_id: str) -> Flow:
    return _BY_ID[flow_id]


def get_any_flow(flow_id: str) -> Flow:
    return _ALL_BY_ID[flow_id]


def list_flows() -> list[Flow]:
    return list(FLOWS)


def list_all_flows() -> list[Flow]:
    return list(ALL_FLOWS)
