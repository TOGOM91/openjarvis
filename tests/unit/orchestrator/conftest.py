"""Fixtures partagées pour les tests de l'orchestrator."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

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
from jarvis.capabilities.tools.base import Tool, ToolResult, tool
from jarvis.capabilities.tools.registry import ToolRegistry
from jarvis.cognition.router import ModelRouter, RoutingPolicy, TaskType
from jarvis.cognition.router.policies import TaskPolicy
from jarvis.orchestrator.deps import Deps
from jarvis.platform.permissions import (
    PermissionChecker,
    PermissionPolicy,
    create_default_session,
)


# ---------------------------------------------------------------------------
# Fake LLM scriptable
# ---------------------------------------------------------------------------


class ScriptedLLMClient(LLMClient):
    """LLM client scripté : à chaque appel, retourne la prochaine réponse
    de la file ``responses``. Pratique pour scripter les sorties planner
    et critic."""

    def __init__(self) -> None:
        self._responses: dict[TaskType, list[str]] = {}
        self.calls: list[dict[str, Any]] = []

    def queue(self, task_type: TaskType, content: str) -> None:
        self._responses.setdefault(task_type, []).append(content)

    def queue_json(self, task_type: TaskType, obj: Any) -> None:
        self.queue(task_type, json.dumps(obj, ensure_ascii=False))

    @property
    def default_model(self) -> str:
        return "scripted"

    async def generate(
        self,
        messages: list[Message],
        model: str | None = None,
        options: GenerationOptions | None = None,
    ) -> LLMResponse:
        # On capture le TaskType implicitement via le modèle utilisé.
        # Comme la fixture router map TaskType→un modèle dédié, on retrouve
        # le bon set de réponses via le model name.
        # Pour simplifier ici, on lit le system prompt pour détecter
        # planner vs critic.
        task = _detect_task(messages)
        self.calls.append(
            {"task": task, "messages": messages, "model": model}
        )
        q = self._responses.get(task)
        if not q:
            raise AssertionError(
                f"Aucune réponse scriptée pour la tâche {task}. "
                f"Queue: {self._responses}"
            )
        content = q.pop(0)
        return LLMResponse(
            content=content,
            model=model or "scripted",
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
        )

    async def stream(
        self,
        messages: list[Message],
        model: str | None = None,
        options: GenerationOptions | None = None,
    ) -> AsyncIterator[StreamChunk]:
        r = await self.generate(messages, model=model, options=options)
        yield StreamChunk(delta=r.content, model=r.model, finish_reason=r.finish_reason)

    async def embed(
        self, text: str, model: str | None = None
    ) -> EmbeddingResponse:
        return EmbeddingResponse(vector=[0.0], model=model or "fake", dimensions=1)

    async def list_models(self) -> list[str]:
        return ["scripted"]

    async def health_check(self) -> bool:
        return True


def _detect_task(messages: list[Message]) -> TaskType:
    """Détecte planner vs critic vs dispatcher depuis le system prompt."""
    if not messages:
        return TaskType.CHAT
    sys_msg = messages[0].content if messages[0].role.value == "system" else ""
    sys_lower = sys_msg.lower()
    if "planner" in sys_lower or "dispatcher" in sys_lower:
        # Le dispatcher utilise aussi TaskType.PLANNING au niveau routing
        return TaskType.PLANNING
    if "critic" in sys_lower:
        return TaskType.CRITIC
    if "assistant personnel local" in sys_lower:
        return TaskType.CHAT  # finalize si on l'utilise
    return TaskType.CHAT


# ---------------------------------------------------------------------------
# Tools de test
# ---------------------------------------------------------------------------


@tool(scopes=["fs.read"])
def fake_read(path: str) -> ToolResult:
    """Stub lecture."""
    return ToolResult.ok(data=f"contenu de {path}", path=path)


@tool(scopes=["fs.write"])
def fake_write(path: str, content: str) -> ToolResult:
    """Stub écriture (scope dangereux fs.write)."""
    return ToolResult.ok(data=f"écrit dans {path}", bytes=len(content))


@tool()
def fake_pure(x: int) -> ToolResult:
    """Tool pur sans scope."""
    return ToolResult.ok(data=x * 2)


@tool()
def fake_failing(message: str) -> ToolResult:
    """Tool qui échoue."""
    return ToolResult.fail(f"intentional failure: {message}", error_type="TestFailure")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def policy() -> PermissionPolicy:
    return PermissionPolicy.model_validate(
        {
            "scopes": {
                "fs.read": {"dangerous": False},
                "fs.write": {"dangerous": True},
                "memory.read": {"dangerous": False},
                "memory.write": {"dangerous": False},
            },
            "roles": {
                "default": {
                    "scopes": ["fs.read", "fs.write", "memory.read", "memory.write"]
                },
            },
            "default_session": {"role": "default"},
        }
    )


@pytest.fixture
def session(policy):
    return create_default_session(policy, session_id="test")


@pytest.fixture
def checker(policy):
    return PermissionChecker(policy)


@pytest.fixture
def memory():
    return WorkingMemory(max_size=100)


@pytest.fixture
def registry(checker):
    reg = ToolRegistry(checker=checker)
    reg.register_many([fake_read, fake_write, fake_pure, fake_failing])
    return reg


@pytest.fixture
def scripted_client():
    return ScriptedLLMClient()


@pytest.fixture
def routing_policy():
    return RoutingPolicy(
        default_model="scripted",
        tasks={
            TaskType.PLANNING: TaskPolicy(preferred="scripted"),
            TaskType.CRITIC: TaskPolicy(preferred="scripted"),
        },
    )


@pytest.fixture
def router(scripted_client, routing_policy):
    return ModelRouter(scripted_client, routing_policy)


@pytest.fixture
def deps(registry, router, memory, session):
    return Deps(
        registry=registry,
        router=router,
        memory=memory,
        session=session,
        settings=None,
    )
