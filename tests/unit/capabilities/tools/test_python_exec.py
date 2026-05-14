"""Tests du tool run_python."""

from __future__ import annotations

import pytest

from jarvis.capabilities.tools.base import ToolContext, execute_tool_func
from jarvis.capabilities.tools.python_exec import (
    all_python_tools,
    run_python,
)


class TestRegistration:
    def test_bundle(self) -> None:
        names = {t.name for t in all_python_tools()}
        assert names == {"run_python"}

    def test_scopes(self) -> None:
        tools = all_python_tools()
        assert tools[0].scopes == ("python.exec",)

    def test_requires_confirmation(self) -> None:
        tools = all_python_tools()
        assert tools[0].requires_confirmation is True


class TestExecution:
    async def test_basic_print(self) -> None:
        r = await execute_tool_func(
            run_python, {"code": "print('hello world')"}, ctx=ToolContext()
        )
        assert r.success
        assert "hello world" in r.data

    async def test_arithmetic(self) -> None:
        r = await execute_tool_func(
            run_python, {"code": "print(2 + 2)"}, ctx=ToolContext()
        )
        assert r.success
        assert "4" in r.data

    async def test_stdlib_import(self) -> None:
        r = await execute_tool_func(
            run_python,
            {"code": "import json; print(json.dumps({'x': 1}))"},
            ctx=ToolContext(),
        )
        assert r.success
        assert '"x"' in r.data

    async def test_error_captured(self) -> None:
        r = await execute_tool_func(
            run_python, {"code": "1/0"}, ctx=ToolContext()
        )
        assert not r.success
        assert r.error_type == "PythonError"
        assert "ZeroDivisionError" in r.meta.get("stderr", "")
        assert r.meta.get("returncode") != 0

    async def test_syntax_error(self) -> None:
        r = await execute_tool_func(
            run_python, {"code": "def foo("}, ctx=ToolContext()
        )
        assert not r.success
        assert "SyntaxError" in r.meta.get("stderr", "")


class TestValidation:
    async def test_empty_code_rejected(self) -> None:
        r = await execute_tool_func(
            run_python, {"code": ""}, ctx=ToolContext()
        )
        assert not r.success
        assert r.error_type == "ValueError"

    async def test_non_string_rejected(self) -> None:
        r = await execute_tool_func(
            run_python, {"code": 123}, ctx=ToolContext()
        )
        assert not r.success


class TestTimeout:
    async def test_long_loop_killed(self) -> None:
        # Boucle longue, on coupe à 1s
        code = "import time; time.sleep(5); print('done')"
        r = await execute_tool_func(
            run_python, {"code": code, "timeout_s": 1}, ctx=ToolContext()
        )
        assert not r.success
        assert r.error_type == "TimeoutError"


class TestOutputLimits:
    async def test_truncation(self) -> None:
        # 200 KB de stdout
        r = await execute_tool_func(
            run_python,
            {"code": "print('x' * 200000)"},
            ctx=ToolContext(),
        )
        assert r.success
        # On doit avoir un marqueur de troncature
        assert "tronqué" in r.data


class TestUTF8:
    async def test_french_accents(self) -> None:
        r = await execute_tool_func(
            run_python,
            {"code": "print('café et résumé')"},
            ctx=ToolContext(),
        )
        assert r.success
        assert "café" in r.data
        assert "résumé" in r.data
