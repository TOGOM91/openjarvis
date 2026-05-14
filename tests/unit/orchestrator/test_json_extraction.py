"""Tests de _extract_json_payload — robustesse face aux sorties LLM."""

from __future__ import annotations

from jarvis.orchestrator.nodes.plan import _extract_json_payload


class TestThinkBlock:
    def test_strips_qwen3_think(self) -> None:
        raw = '<think>\nOK je vais répondre\n</think>\n{"steps": []}'
        assert _extract_json_payload(raw) == '{"steps": []}'

    def test_strips_inline_think(self) -> None:
        raw = '<think>reasoning</think> {"a": 1}'
        assert '{"a": 1}' in _extract_json_payload(raw)

    def test_no_think_unchanged(self) -> None:
        raw = '{"a": 1}'
        assert _extract_json_payload(raw) == '{"a": 1}'


class TestMarkdownFence:
    def test_strips_json_fence(self) -> None:
        raw = '```json\n{"x": 2}\n```'
        assert _extract_json_payload(raw) == '{"x": 2}'

    def test_strips_bare_fence(self) -> None:
        raw = '```\n{"x": 2}\n```'
        assert _extract_json_payload(raw) == '{"x": 2}'


class TestExtremeBraces:
    def test_strips_preamble(self) -> None:
        raw = 'Voici le plan :\n{"steps": []}'
        assert _extract_json_payload(raw) == '{"steps": []}'

    def test_strips_postamble(self) -> None:
        raw = '{"steps": []}\nVoilà !'
        assert _extract_json_payload(raw) == '{"steps": []}'


class TestCombined:
    def test_think_plus_fence(self) -> None:
        raw = '<think>thinking</think>\n```json\n{"a": 1}\n```'
        result = _extract_json_payload(raw)
        assert result == '{"a": 1}'

    def test_preserves_nested_json(self) -> None:
        raw = '<think>x</think> {"outer": {"inner": "value"}}'
        result = _extract_json_payload(raw)
        assert '"outer"' in result and '"inner"' in result
