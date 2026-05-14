"""Fixtures partagées pour les tests gateway.

On construit un ``AppState`` mocké qui n'appelle pas Ollama (utilise un
``ScriptedLLMClient`` à la place) — ça nous permet de tester toute la
chaîne HTTP → graphe → tools sans dépendance externe.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from jarvis.adapters.llm.base import (
    EmbeddingResponse,
    FinishReason,
    GenerationOptions,
    LLMClient,
    LLMResponse,
    Message,
    StreamChunk,
    TokenUsage,
)
from jarvis.capabilities.memory.working import WorkingMemory
from jarvis.capabilities.tools.base import ToolResult, tool
from jarvis.capabilities.tools.registry import ToolRegistry
from jarvis.cognition.router import ModelRouter, RoutingPolicy
from jarvis.cognition.router.policies import TaskPolicy, TaskType
from jarvis.gateway.app import create_app
from jarvis.gateway.bootstrap import AppState
from jarvis.gateway.session_manager import SessionManager
from jarvis.platform.audit import AuditLogger
from jarvis.platform.config import Settings
from jarvis.platform.permissions import PermissionChecker, PermissionPolicy
from jarvis.platform.sandbox import Sandbox


# ---------------------------------------------------------------------------
# Fake LLM scriptable (copié de orchestrator/conftest.py — gardé local pour
# isolation)
# ---------------------------------------------------------------------------


class ScriptedLLMClient(LLMClient):
    def __init__(self) -> None:
        self._responses: dict[TaskType, list[str]] = {}
        self.calls: list[dict] = []

    def queue(self, task_type: TaskType, content: str) -> None:
        self._responses.setdefault(task_type, []).append(content)

    def queue_json(self, task_type: TaskType, obj: Any) -> None:
        self.queue(task_type, json.dumps(obj, ensure_ascii=False))

    @property
    def default_model(self) -> str:
        return "scripted"

    async def generate(self, messages, model=None, options=None) -> LLMResponse:
        task = _detect_task(messages)
        self.calls.append({"task": task, "messages": messages})
        q = self._responses.get(task)
        if not q:
            raise AssertionError(f"Aucune réponse scriptée pour {task}")
        content = q.pop(0)
        return LLMResponse(
            content=content,
            model="scripted",
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
        )

    async def stream(self, messages, model=None, options=None) -> AsyncIterator[StreamChunk]:
        r = await self.generate(messages, model=model, options=options)
        yield StreamChunk(delta=r.content, model="scripted", finish_reason=r.finish_reason)

    async def embed(self, text, model=None) -> EmbeddingResponse:
        return EmbeddingResponse(vector=[0.0], model="fake", dimensions=1)

    async def list_models(self) -> list[str]:
        return ["scripted"]

    async def health_check(self) -> bool:
        return True


def _detect_task(messages: list[Message]) -> TaskType:
    if not messages:
        return TaskType.CHAT
    sys_msg = messages[0].content if messages[0].role.value == "system" else ""
    sys_lower = sys_msg.lower()
    if "planner" in sys_lower:
        return TaskType.PLANNING
    if "critic" in sys_lower:
        return TaskType.CRITIC
    return TaskType.CHAT


# ---------------------------------------------------------------------------
# Tools de test
# ---------------------------------------------------------------------------


@tool(scopes=["fs.read"])
def fake_list(path: str) -> ToolResult:
    """Stub list."""
    return ToolResult.ok(data=["a.txt", "b.txt"], path=path)


@tool(scopes=["fs.write"])
def fake_save(path: str, content: str) -> ToolResult:
    """Stub save (scope dangereux)."""
    return ToolResult.ok(data=f"saved to {path}", bytes_written=len(content))


# ---------------------------------------------------------------------------
# AppState mocké pour tests
# ---------------------------------------------------------------------------


@pytest.fixture
def settings_dir(tmp_path: Path) -> Path:
    """Crée des fichiers de config minimaux pour les tests."""
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "default.yaml").write_text(
        f"""
system:
  name: jarvis-test
  workspace: {tmp_path / "ws"}
  data_dir: {tmp_path / "data"}
audit:
  enabled: false
""",
        encoding="utf-8",
    )
    (cfg / "permissions.yaml").write_text(
        """
scopes:
  fs.read: {dangerous: false}
  fs.write: {dangerous: true}
  memory.read: {dangerous: false}
  memory.write: {dangerous: false}
roles:
  default: {scopes: [fs.read, fs.write, memory.read, memory.write]}
default_session: {role: default}
remote_blocked_scopes:
  - fs.write
""",
        encoding="utf-8",
    )
    (cfg / "models.yaml").write_text(
        """
default_model: scripted
""",
        encoding="utf-8",
    )
    return cfg


@pytest.fixture
def scripted_client() -> ScriptedLLMClient:
    return ScriptedLLMClient()


@pytest.fixture
def mock_app_state(
    settings_dir: Path, scripted_client: ScriptedLLMClient, tmp_path: Path
) -> AppState:
    """Construit un AppState complet avec ScriptedLLMClient injecté."""
    settings = Settings.load(settings_dir / "default.yaml")
    settings.ensure_directories()

    policy = PermissionPolicy.load(settings_dir / "permissions.yaml")
    checker = PermissionChecker(policy)
    audit = AuditLogger(tmp_path / "audit.jsonl", enabled=False)
    sandbox = Sandbox(workspace=settings.system.workspace)
    memory = WorkingMemory(max_size=100)

    registry = ToolRegistry(
        checker=checker, audit=audit, sandbox=sandbox, settings=settings
    )
    registry.register_many([fake_list, fake_save])

    routing = RoutingPolicy(
        default_model="scripted",
        tasks={
            TaskType.PLANNING: TaskPolicy(preferred="scripted"),
            TaskType.CRITIC: TaskPolicy(preferred="scripted"),
        },
    )
    router = ModelRouter(scripted_client, routing)

    sessions = SessionManager(policy, resume_ttl_s=600.0)

    from jarvis.orchestrator.deps import Deps
    from jarvis.orchestrator.graph import build_graph

    def build_graph_for(
        session, request_context=None, event_bus=None
    ):
        return build_graph(
            Deps(
                registry=registry,
                router=router,
                memory=memory,
                session=session,
                settings=settings,
                request_context=request_context,
                event_bus=event_bus,
            )
        )

    # Token store en mémoire pour les tests
    from jarvis.platform.auth import TokenStore
    token_store = TokenStore(tmp_path / "auth.json")

    # Agent registry minimal pour rétro-compat
    from jarvis.orchestrator.agents import AgentRegistry, DefaultAgent
    from jarvis.orchestrator.meta_graph import build_meta_graph

    agent_registry = AgentRegistry()
    agent_registry.register(DefaultAgent())

    def build_meta_graph_for(
        session, request_context=None, event_bus=None
    ):
        deps = Deps(
            registry=registry,
            router=router,
            memory=memory,
            session=session,
            settings=settings,
            request_context=request_context,
            event_bus=event_bus,
        )
        return build_meta_graph(deps, agent_registry)

    return AppState(
        settings=settings,
        policy=policy,
        checker=checker,
        audit=audit,
        sandbox=sandbox,
        memory=memory,
        registry=registry,
        llm_client=scripted_client,
        router=router,
        sessions=sessions,
        token_store=token_store,
        build_graph_for=build_graph_for,
        agent_registry=agent_registry,
        build_meta_graph_for=build_meta_graph_for,
    )


@pytest.fixture
async def client(mock_app_state: AppState) -> AsyncIterator[httpx.AsyncClient]:
    """Client HTTP ASGI pour interroger l'app sans serveur."""
    app = create_app(app_state=mock_app_state)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as c:
        # Lifespan startup
        async with app.router.lifespan_context(app):
            yield c
