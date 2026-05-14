"""Tests du client Ollama avec respx (httpx mocké)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from jarvis.adapters.llm.base import (
    FinishReason,
    GenerationOptions,
    Message,
    ToolDefinition,
)
from jarvis.adapters.llm.ollama_client import OllamaClient
from jarvis.platform.errors import LLMResponseError, LLMUnavailable


BASE_URL = "http://localhost:11434"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def client() -> AsyncIterator[OllamaClient]:
    c = OllamaClient(
        base_url=BASE_URL,
        default_model="qwen3:4b",
        max_retries=3,
        backoff_base_s=0.0,
    )
    yield c
    await c.aclose()


@pytest.fixture
def mock_http():
    with respx.mock(assert_all_called=False) as router:
        yield router


# ---------------------------------------------------------------------------
# Génération non streamée
# ---------------------------------------------------------------------------


class TestGenerate:
    async def test_basic_generation(self, client, mock_http):
        mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": "Bonjour !"},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                },
            )
        )
        resp = await client.generate([Message.user("Salut")])
        assert resp.content == "Bonjour !"
        assert resp.model == "qwen3:4b"
        assert resp.finish_reason is FinishReason.STOP
        assert resp.usage.prompt_tokens == 10
        assert resp.usage.completion_tokens == 5
        assert resp.latency_s >= 0

    async def test_options_translated_to_ollama_format(self, client, mock_http):
        route = mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "qwen3:4b",
                    "message": {"content": "ok"},
                    "done": True,
                },
            )
        )
        await client.generate(
            [Message.user("hi")],
            options=GenerationOptions(
                temperature=0.2,
                max_tokens=100,
                stop=["\n\n"],
                seed=42,
                response_format="json",
            ),
        )
        body = json.loads(route.calls[0].request.content)
        assert body["model"] == "qwen3:4b"
        assert body["stream"] is False
        assert body["options"]["temperature"] == 0.2
        assert body["options"]["num_predict"] == 100
        assert body["options"]["stop"] == ["\n\n"]
        assert body["options"]["seed"] == 42
        assert body["format"] == "json"

    async def test_explicit_model_overrides_default(self, client, mock_http):
        route = mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(
                200,
                json={"model": "deepseek-coder:6.7b", "message": {"content": "x"}, "done": True},
            )
        )
        await client.generate([Message.user("hi")], model="deepseek-coder:6.7b")
        body = json.loads(route.calls[0].request.content)
        assert body["model"] == "deepseek-coder:6.7b"

    async def test_tool_calls_in_response(self, client, mock_http):
        mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "function": {
                                    "name": "read_file",
                                    "arguments": {"path": "/etc/hostname"},
                                },
                            }
                        ],
                    },
                    "done": True,
                },
            )
        )
        resp = await client.generate([Message.user("lis un fichier")])
        assert resp.finish_reason is FinishReason.TOOL_CALLS
        assert len(resp.tool_calls) == 1
        tc = resp.tool_calls[0]
        assert tc.name == "read_file"
        assert tc.arguments == {"path": "/etc/hostname"}
        assert tc.id == "call_abc"

    async def test_tool_calls_string_arguments_are_parsed(self, client, mock_http):
        mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "/x"}',
                                }
                            }
                        ]
                    },
                    "done": True,
                },
            )
        )
        resp = await client.generate([Message.user("hi")])
        assert resp.tool_calls[0].arguments == {"path": "/x"}

    async def test_tools_payload_is_sent(self, client, mock_http):
        route = mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(
                200,
                json={"model": "qwen3:4b", "message": {"content": "x"}, "done": True},
            )
        )
        await client.generate(
            [Message.user("hi")],
            options=GenerationOptions(
                tools=[
                    ToolDefinition(
                        name="read_file",
                        description="lit un fichier",
                        parameters={
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    )
                ]
            ),
        )
        body = json.loads(route.calls[0].request.content)
        assert body["tools"][0]["function"]["name"] == "read_file"
        assert body["tools"][0]["function"]["parameters"]["required"] == ["path"]

    async def test_messages_serialization(self, client, mock_http):
        route = mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(
                200,
                json={"model": "qwen3:4b", "message": {"content": "ok"}, "done": True},
            )
        )
        await client.generate(
            [
                Message.system("system instruction"),
                Message.user("question"),
                Message.assistant("réponse précédente"),
                Message.tool_result(
                    tool_call_id="c1", content="résultat", name="read_file"
                ),
            ]
        )
        body = json.loads(route.calls[0].request.content)
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][1]["role"] == "user"
        assert body["messages"][2]["role"] == "assistant"
        assert body["messages"][3]["role"] == "tool"
        assert body["messages"][3]["tool_call_id"] == "c1"
        assert body["messages"][3]["name"] == "read_file"


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


class TestStream:
    async def test_streams_chunks_and_terminates(self, client, mock_http):
        ndjson = "\n".join(
            [
                '{"model":"qwen3:4b","message":{"content":"Bon"},"done":false}',
                '{"model":"qwen3:4b","message":{"content":"jour"},"done":false}',
                '{"model":"qwen3:4b","message":{"content":"!"},"done":true,'
                '"done_reason":"stop","prompt_eval_count":3,"eval_count":4}',
            ]
        )
        mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(200, content=ndjson)
        )
        chunks = []
        async for chunk in client.stream([Message.user("salut")]):
            chunks.append(chunk)
        assert len(chunks) == 3
        assert "".join(c.delta for c in chunks) == "Bonjour!"
        assert chunks[0].finish_reason is None
        assert chunks[-1].finish_reason is FinishReason.STOP
        assert chunks[-1].usage is not None
        assert chunks[-1].usage.completion_tokens == 4

    async def test_stream_passes_stream_true(self, client, mock_http):
        route = mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(
                200,
                content='{"model":"qwen3:4b","message":{"content":"x"},"done":true}',
            )
        )
        async for _ in client.stream([Message.user("x")]):
            pass
        body = json.loads(route.calls[0].request.content)
        assert body["stream"] is True

    async def test_stream_ignores_empty_lines(self, client, mock_http):
        content = (
            '{"model":"qwen3:4b","message":{"content":"a"},"done":false}\n'
            "\n"
            "   \n"
            '{"model":"qwen3:4b","message":{"content":"b"},"done":true}\n'
        )
        mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(200, content=content)
        )
        chunks = [c async for c in client.stream([Message.user("x")])]
        assert len(chunks) == 2

    async def test_stream_invalid_json_raises(self, client, mock_http):
        mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(200, content="this is not json\n")
        )
        with pytest.raises(LLMResponseError):
            async for _ in client.stream([Message.user("x")]):
                pass

    async def test_stream_http_error_raises(self, client, mock_http):
        mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(404, content="model not found")
        )
        with pytest.raises(LLMResponseError):
            async for _ in client.stream([Message.user("x")]):
                pass


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class TestEmbed:
    async def test_embed_returns_vector(self, client, mock_http):
        mock_http.post(f"{BASE_URL}/api/embeddings").mock(
            return_value=httpx.Response(200, json={"embedding": [0.1, 0.2, 0.3, 0.4]})
        )
        resp = await client.embed("hello world")
        assert resp.vector == [0.1, 0.2, 0.3, 0.4]
        assert resp.dimensions == 4

    async def test_embed_missing_vector_raises(self, client, mock_http):
        mock_http.post(f"{BASE_URL}/api/embeddings").mock(
            return_value=httpx.Response(200, json={"error": "no model"})
        )
        with pytest.raises(LLMResponseError):
            await client.embed("hi")


# ---------------------------------------------------------------------------
# list_models / health_check
# ---------------------------------------------------------------------------


class TestModelDiscovery:
    async def test_list_models(self, client, mock_http):
        mock_http.get(f"{BASE_URL}/api/tags").mock(
            return_value=httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "qwen3:4b", "size": 0},
                        {"name": "deepseek-coder:6.7b", "size": 0},
                    ]
                },
            )
        )
        assert await client.list_models() == ["qwen3:4b", "deepseek-coder:6.7b"]

    async def test_health_check_ok(self, client, mock_http):
        mock_http.get(f"{BASE_URL}/api/tags").mock(
            return_value=httpx.Response(200, json={"models": []})
        )
        assert await client.health_check() is True

    async def test_health_check_failure(self, client, mock_http):
        mock_http.get(f"{BASE_URL}/api/tags").mock(
            side_effect=httpx.ConnectError("refused")
        )
        assert await client.health_check() is False


# ---------------------------------------------------------------------------
# Retry & erreurs
# ---------------------------------------------------------------------------


class TestRetryAndErrors:
    async def test_5xx_triggers_retry_then_succeeds(self, client, mock_http):
        route = mock_http.post(f"{BASE_URL}/api/chat").mock(
            side_effect=[
                httpx.Response(503, text="busy"),
                httpx.Response(503, text="busy"),
                httpx.Response(
                    200,
                    json={"model": "qwen3:4b", "message": {"content": "ok"}, "done": True},
                ),
            ]
        )
        resp = await client.generate([Message.user("hi")])
        assert resp.content == "ok"
        assert route.call_count == 3

    async def test_5xx_exhausts_retries_raises_unavailable(self, client, mock_http):
        mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(503, text="busy")
        )
        with pytest.raises(LLMUnavailable):
            await client.generate([Message.user("hi")])

    async def test_4xx_does_not_retry(self, client, mock_http):
        route = mock_http.post(f"{BASE_URL}/api/chat").mock(
            return_value=httpx.Response(400, text="bad request: model missing")
        )
        with pytest.raises(LLMResponseError):
            await client.generate([Message.user("hi")])
        assert route.call_count == 1

    async def test_connect_error_retries(self, client, mock_http):
        route = mock_http.post(f"{BASE_URL}/api/chat").mock(
            side_effect=[
                httpx.ConnectError("refused"),
                httpx.ConnectError("refused"),
                httpx.Response(
                    200,
                    json={"model": "x", "message": {"content": "ok"}, "done": True},
                ),
            ]
        )
        resp = await client.generate([Message.user("hi")])
        assert resp.content == "ok"
        assert route.call_count == 3

    async def test_connect_error_exhausts_retries(self, client, mock_http):
        mock_http.post(f"{BASE_URL}/api/chat").mock(
            side_effect=httpx.ConnectError("refused")
        )
        with pytest.raises(LLMUnavailable) as exc:
            await client.generate([Message.user("hi")])
        assert "injoignable" in exc.value.message.lower()
        assert exc.value.context["base_url"] == BASE_URL
