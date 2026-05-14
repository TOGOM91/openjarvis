"""Tests des types de l'interface LLM."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from jarvis.adapters.llm.base import (
    FinishReason,
    GenerationOptions,
    LLMResponse,
    Message,
    Role,
    ToolCall,
    ToolDefinition,
    TokenUsage,
)


# ---------------------------------------------------------------------------
# Message
# ---------------------------------------------------------------------------


class TestMessageFactories:
    def test_system(self) -> None:
        m = Message.system("you are helpful")
        assert m.role is Role.SYSTEM
        assert m.content == "you are helpful"

    def test_user(self) -> None:
        m = Message.user("hi")
        assert m.role is Role.USER

    def test_assistant_text_only(self) -> None:
        m = Message.assistant("hello")
        assert m.role is Role.ASSISTANT
        assert m.content == "hello"
        assert m.tool_calls == []

    def test_assistant_with_tool_calls(self) -> None:
        tc = ToolCall(id="c1", name="read_file", arguments={"path": "/x"})
        m = Message.assistant(tool_calls=[tc])
        assert m.tool_calls == [tc]
        assert m.content == ""

    def test_tool_result_links_to_call(self) -> None:
        m = Message.tool_result(tool_call_id="c1", content="ok", name="read_file")
        assert m.role is Role.TOOL
        assert m.tool_call_id == "c1"
        assert m.name == "read_file"


class TestMessageValidation:
    def test_rejects_unknown_fields(self) -> None:
        with pytest.raises(ValidationError):
            Message.model_validate({"role": "user", "content": "x", "extra": 1})


# ---------------------------------------------------------------------------
# ToolCall / ToolDefinition
# ---------------------------------------------------------------------------


class TestToolCall:
    def test_arguments_default_empty(self) -> None:
        tc = ToolCall(id="x", name="t")
        assert tc.arguments == {}

    def test_keeps_arbitrary_arg_types(self) -> None:
        tc = ToolCall(
            id="x", name="t", arguments={"path": "/a", "n": 3, "deep": {"k": [1, 2]}}
        )
        assert tc.arguments["deep"]["k"] == [1, 2]


class TestToolDefinition:
    def test_default_parameters_is_empty_object_schema(self) -> None:
        td = ToolDefinition(name="t", description="d")
        assert td.parameters == {"type": "object", "properties": {}}


# ---------------------------------------------------------------------------
# GenerationOptions
# ---------------------------------------------------------------------------


class TestGenerationOptions:
    def test_all_optional(self) -> None:
        opts = GenerationOptions()
        assert opts.temperature is None
        assert opts.max_tokens is None
        assert opts.tools == []

    def test_temperature_bounds(self) -> None:
        with pytest.raises(ValidationError):
            GenerationOptions(temperature=-0.1)
        with pytest.raises(ValidationError):
            GenerationOptions(temperature=2.1)
        # 0 et 2 doivent passer
        GenerationOptions(temperature=0.0)
        GenerationOptions(temperature=2.0)

    def test_top_p_bounds(self) -> None:
        with pytest.raises(ValidationError):
            GenerationOptions(top_p=1.5)

    def test_max_tokens_positive(self) -> None:
        with pytest.raises(ValidationError):
            GenerationOptions(max_tokens=0)

    def test_rejects_unknown_field(self) -> None:
        with pytest.raises(ValidationError):
            GenerationOptions(typo_temp=0.5)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# LLMResponse
# ---------------------------------------------------------------------------


class TestLLMResponse:
    def test_minimal_construction(self) -> None:
        r = LLMResponse(content="hi", model="qwen3:4b")
        assert r.finish_reason is FinishReason.UNKNOWN
        assert r.usage.total_tokens == 0

    def test_token_usage_total(self) -> None:
        u = TokenUsage(prompt_tokens=10, completion_tokens=20)
        assert u.total_tokens == 30

    def test_serializable_to_json(self) -> None:
        """Contrat : doit être sérialisable JSON pour l'audit."""
        r = LLMResponse(
            content="hi",
            model="qwen3:4b",
            finish_reason=FinishReason.STOP,
            tool_calls=[ToolCall(id="c1", name="t")],
            usage=TokenUsage(prompt_tokens=5, completion_tokens=7),
            latency_s=0.42,
            raw_meta={"server_version": "0.5.1"},
        )
        encoded = r.model_dump_json()
        # Doit roundtrip
        r2 = LLMResponse.model_validate_json(encoded)
        assert r2.content == r.content
        assert r2.tool_calls[0].id == "c1"
