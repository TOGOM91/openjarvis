"""Tests du ModelRouter.

On utilise un FakeLLMClient en mémoire — c'est plus propre que de mocker
httpx, puisque ce qu'on teste ici est la **logique de routage**, pas la
communication HTTP (déjà couverte par test_ollama_client.py).
"""

from __future__ import annotations

from collections.abc import AsyncIterator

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
from jarvis.cognition.router.model_router import ModelRouter, RoutedResponse
from jarvis.cognition.router.policies import RoutingPolicy, TaskPolicy, TaskType
from jarvis.platform.errors import LLMUnavailable


# ---------------------------------------------------------------------------
# Fake client
# ---------------------------------------------------------------------------


class FakeLLMClient(LLMClient):
    """Client LLM en mémoire pour les tests.

    Comportement contrôlable :
    - ``unavailable_models``  : ces modèles lèvent LLMUnavailable à l'appel.
    - ``responses``           : map model → contenu à renvoyer.
    - ``calls``               : log des appels (model, options, messages).
    """

    def __init__(
        self,
        unavailable_models: set[str] | None = None,
        responses: dict[str, str] | None = None,
        default_response: str = "ok",
    ) -> None:
        self.unavailable_models = unavailable_models or set()
        self.responses = responses or {}
        self.default_response = default_response
        self.calls: list[dict] = []
        self.embed_calls: list[dict] = []

    @property
    def default_model(self) -> str:
        return "fake-default"

    async def generate(
        self,
        messages: list[Message],
        model: str | None = None,
        options: GenerationOptions | None = None,
    ) -> LLMResponse:
        m = model or self.default_model
        self.calls.append({"model": m, "options": options, "messages": list(messages)})
        if m in self.unavailable_models:
            raise LLMUnavailable(
                f"fake unavailable: {m}", context={"model": m}
            )
        content = self.responses.get(m, self.default_response)
        return LLMResponse(
            content=content,
            model=m,
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
        )

    async def stream(
        self,
        messages: list[Message],
        model: str | None = None,
        options: GenerationOptions | None = None,
    ) -> AsyncIterator[StreamChunk]:
        m = model or self.default_model
        self.calls.append({"model": m, "options": options, "stream": True})
        if m in self.unavailable_models:
            raise LLMUnavailable(f"fake unavailable: {m}", context={"model": m})
        content = self.responses.get(m, self.default_response)
        # Streame caractère par caractère
        for ch in content:
            yield StreamChunk(delta=ch, model=m)
        yield StreamChunk(delta="", model=m, finish_reason=FinishReason.STOP)

    async def embed(self, text: str, model: str | None = None) -> EmbeddingResponse:
        m = model or self.default_model
        self.embed_calls.append({"model": m, "text": text})
        if m in self.unavailable_models:
            raise LLMUnavailable(f"fake unavailable: {m}", context={"model": m})
        return EmbeddingResponse(vector=[0.1, 0.2], model=m, dimensions=2)

    async def list_models(self) -> list[str]:
        return ["fake-default"]

    async def health_check(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def policy() -> RoutingPolicy:
    return RoutingPolicy(
        default_model="default-m",
        tasks={
            TaskType.PLANNING: TaskPolicy(
                preferred="big",
                fallbacks=["medium", "small"],
                options={"temperature": 0.2, "max_tokens": 100},
            ),
            TaskType.CODE: TaskPolicy(
                preferred="coder",
                fallbacks=[],
                options={"temperature": 0.0},
            ),
            TaskType.EMBEDDING: TaskPolicy(
                preferred="embedder",
                fallbacks=["embedder-2"],
            ),
        },
    )


# ---------------------------------------------------------------------------
# Routage nominal
# ---------------------------------------------------------------------------


class TestInvokeNominal:
    async def test_uses_preferred_model_when_available(
        self, policy: RoutingPolicy
    ) -> None:
        client = FakeLLMClient(responses={"big": "from big"})
        router = ModelRouter(client, policy)
        result = await router.invoke(TaskType.PLANNING, [Message.user("hi")])
        assert result.used_model == "big"
        assert result.preferred_model == "big"
        assert result.degraded is False
        assert result.response.content == "from big"
        assert result.attempts == ("big",)

    async def test_unknown_task_uses_default_model(
        self, policy: RoutingPolicy
    ) -> None:
        client = FakeLLMClient()
        router = ModelRouter(client, policy)
        result = await router.invoke(TaskType.FAST_REACT, [Message.user("hi")])
        assert result.used_model == "default-m"
        assert result.degraded is False  # default-m est le préféré implicite

    async def test_policy_options_applied(self, policy: RoutingPolicy) -> None:
        client = FakeLLMClient()
        router = ModelRouter(client, policy)
        await router.invoke(TaskType.PLANNING, [Message.user("hi")])
        assert client.calls[0]["options"].temperature == 0.2
        assert client.calls[0]["options"].max_tokens == 100

    async def test_caller_options_override_policy(
        self, policy: RoutingPolicy
    ) -> None:
        client = FakeLLMClient()
        router = ModelRouter(client, policy)
        await router.invoke(
            TaskType.PLANNING,
            [Message.user("hi")],
            options=GenerationOptions(temperature=0.99),
        )
        assert client.calls[0]["options"].temperature == 0.99
        # max_tokens conservé depuis la policy
        assert client.calls[0]["options"].max_tokens == 100


# ---------------------------------------------------------------------------
# Fallback en cascade
# ---------------------------------------------------------------------------


class TestFallback:
    async def test_falls_back_to_medium_when_big_down(
        self, policy: RoutingPolicy
    ) -> None:
        client = FakeLLMClient(
            unavailable_models={"big"},
            responses={"medium": "from medium"},
        )
        router = ModelRouter(client, policy)
        result = await router.invoke(TaskType.PLANNING, [Message.user("hi")])
        assert result.used_model == "medium"
        assert result.degraded is True
        assert result.attempts == ("big", "medium")
        assert len(result.errors) == 1
        assert "big" in result.errors[0]

    async def test_falls_back_to_small_when_two_down(
        self, policy: RoutingPolicy
    ) -> None:
        client = FakeLLMClient(
            unavailable_models={"big", "medium"},
            responses={"small": "from small"},
        )
        router = ModelRouter(client, policy)
        result = await router.invoke(TaskType.PLANNING, [Message.user("hi")])
        assert result.used_model == "small"
        assert result.attempts == ("big", "medium", "small")
        assert len(result.errors) == 2

    async def test_all_candidates_fail_raises_unavailable(
        self, policy: RoutingPolicy
    ) -> None:
        client = FakeLLMClient(unavailable_models={"big", "medium", "small"})
        router = ModelRouter(client, policy)
        with pytest.raises(LLMUnavailable) as exc:
            await router.invoke(TaskType.PLANNING, [Message.user("hi")])
        ctx = exc.value.context
        assert ctx["task_type"] == "planning"
        assert ctx["attempts"] == ["big", "medium", "small"]
        assert len(ctx["errors"]) == 3

    async def test_no_fallback_means_no_retry(self, policy: RoutingPolicy) -> None:
        client = FakeLLMClient(unavailable_models={"coder"})
        router = ModelRouter(client, policy)
        with pytest.raises(LLMUnavailable):
            await router.invoke(TaskType.CODE, [Message.user("hi")])
        # Seul "coder" a été tenté
        assert [c["model"] for c in client.calls] == ["coder"]


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


class TestStreaming:
    async def test_streams_from_preferred(self, policy: RoutingPolicy) -> None:
        client = FakeLLMClient(responses={"big": "hello"})
        router = ModelRouter(client, policy)
        chunks = []
        async for chunk in router.stream(TaskType.PLANNING, [Message.user("hi")]):
            chunks.append(chunk)
        # Le fake produit un chunk par caractère + un final
        text = "".join(c.delta for c in chunks)
        assert text == "hello"
        assert chunks[-1].finish_reason is FinishReason.STOP

    async def test_stream_fallback_before_first_chunk(
        self, policy: RoutingPolicy
    ) -> None:
        client = FakeLLMClient(
            unavailable_models={"big"},
            responses={"medium": "ab"},
        )
        router = ModelRouter(client, policy)
        text = ""
        async for chunk in router.stream(TaskType.PLANNING, [Message.user("hi")]):
            text += chunk.delta
        assert text == "ab"

    async def test_stream_all_fail_raises(self, policy: RoutingPolicy) -> None:
        client = FakeLLMClient(unavailable_models={"big", "medium", "small"})
        router = ModelRouter(client, policy)
        with pytest.raises(LLMUnavailable):
            async for _ in router.stream(TaskType.PLANNING, [Message.user("hi")]):
                pass


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class TestEmbed:
    async def test_embed_uses_embedding_task_policy(
        self, policy: RoutingPolicy
    ) -> None:
        client = FakeLLMClient()
        router = ModelRouter(client, policy)
        resp = await router.embed("texte")
        assert resp.model == "embedder"
        assert client.embed_calls[0]["model"] == "embedder"

    async def test_embed_fallback(self, policy: RoutingPolicy) -> None:
        client = FakeLLMClient(unavailable_models={"embedder"})
        router = ModelRouter(client, policy)
        resp = await router.embed("texte")
        assert resp.model == "embedder-2"

    async def test_embed_all_fail(self, policy: RoutingPolicy) -> None:
        client = FakeLLMClient(unavailable_models={"embedder", "embedder-2"})
        router = ModelRouter(client, policy)
        with pytest.raises(LLMUnavailable):
            await router.embed("texte")


# ---------------------------------------------------------------------------
# RoutedResponse — sérialisation et accès
# ---------------------------------------------------------------------------


class TestRoutedResponse:
    async def test_routed_response_is_immutable(
        self, policy: RoutingPolicy
    ) -> None:
        client = FakeLLMClient()
        router = ModelRouter(client, policy)
        result = await router.invoke(TaskType.PLANNING, [Message.user("hi")])
        assert isinstance(result, RoutedResponse)
        with pytest.raises(Exception):  # frozen dataclass
            result.used_model = "x"  # type: ignore[misc]
