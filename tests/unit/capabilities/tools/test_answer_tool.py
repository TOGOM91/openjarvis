"""Tests du tool ``answer``."""

from __future__ import annotations

from jarvis.capabilities.tools.base import ToolContext, execute_tool_func
from jarvis.capabilities.tools.conversation import (
    all_conversation_tools,
    answer,
)


class TestAnswerTool:
    async def test_returns_text_as_data(self) -> None:
        r = await execute_tool_func(
            answer, {"text": "Bonjour, je suis Jarvis."}, ctx=ToolContext()
        )
        assert r.success
        assert r.data == "Bonjour, je suis Jarvis."

    async def test_meta_kind_answer(self) -> None:
        r = await execute_tool_func(
            answer, {"text": "x"}, ctx=ToolContext()
        )
        assert r.meta.get("kind") == "answer"

    def test_bundle_contains_only_answer(self) -> None:
        names = {t.name for t in all_conversation_tools()}
        assert names == {"answer"}
