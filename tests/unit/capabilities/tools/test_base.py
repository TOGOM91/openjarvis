"""Tests des fondations du système de tools."""

from __future__ import annotations

import pytest

from jarvis.capabilities.tools.base import (
    Tool,
    ToolContext,
    ToolResult,
    build_args_model,
    execute_tool_func,
    tool,
)


# ---------------------------------------------------------------------------
# ToolResult
# ---------------------------------------------------------------------------


class TestToolResult:
    def test_ok_factory(self) -> None:
        r = ToolResult.ok(data="hello")
        assert r.success is True
        assert r.data == "hello"
        assert r.error == ""

    def test_fail_factory(self) -> None:
        r = ToolResult.fail("oops", error_type="FileNotFoundError")
        assert r.success is False
        assert r.error == "oops"
        assert r.error_type == "FileNotFoundError"

    def test_audit_dict_for_success(self) -> None:
        r = ToolResult.ok(data="abcd")
        d = r.to_audit_dict()
        assert d["success"] is True
        assert d["data_shape"] == {"type": "str", "len": 4}

    def test_audit_dict_for_failure(self) -> None:
        r = ToolResult.fail("nope", error_type="X")
        d = r.to_audit_dict()
        assert "error" in d
        assert "data_shape" not in d  # data is None

    def test_audit_dict_shape_for_lists(self) -> None:
        r = ToolResult.ok(data=[1, 2, 3])
        assert r.to_audit_dict()["data_shape"] == {"type": "list", "len": 3}

    def test_audit_dict_shape_for_dicts(self) -> None:
        r = ToolResult.ok(data={"a": 1, "b": 2})
        d = r.to_audit_dict()
        assert d["data_shape"]["type"] == "dict"
        assert set(d["data_shape"]["keys"]) == {"a", "b"}


# ---------------------------------------------------------------------------
# build_args_model — génération de schéma depuis signatures
# ---------------------------------------------------------------------------


class TestBuildArgsModel:
    def test_simple_signature(self) -> None:
        def f(path: str, n: int = 10) -> str:
            return ""

        model, accepts_ctx = build_args_model(f, "f")
        assert accepts_ctx is False
        # Le modèle doit valider correctement
        inst = model(path="/x")
        assert inst.n == 10
        # Et rejeter les types incompatibles
        with pytest.raises(Exception):
            model(path=42)

    def test_ctx_is_excluded(self) -> None:
        def f(path: str, ctx: ToolContext) -> str:
            return ""

        model, accepts_ctx = build_args_model(f, "f")
        assert accepts_ctx is True
        # ctx ne doit pas figurer dans les champs du modèle
        assert "ctx" not in model.model_fields

    def test_required_vs_optional(self) -> None:
        def f(req: str, opt: int = 5) -> str:
            return ""

        model, _ = build_args_model(f, "f")
        schema = model.model_json_schema()
        assert "req" in schema.get("required", [])
        assert "opt" not in schema.get("required", [])

    def test_unannotated_params_default_to_str(self) -> None:
        def f(x) -> str:  # type: ignore[no-untyped-def]
            return ""

        model, _ = build_args_model(f, "f")
        # x doit être traité comme str
        model(x="ok")

    def test_varargs_rejected(self) -> None:
        def f(*args: str) -> str:
            return ""

        with pytest.raises(Exception):
            build_args_model(f, "f")

    def test_kwargs_rejected(self) -> None:
        def f(**kwargs: str) -> str:
            return ""

        with pytest.raises(Exception):
            build_args_model(f, "f")


# ---------------------------------------------------------------------------
# Décorateur @tool
# ---------------------------------------------------------------------------


class TestDecorator:
    def test_basic_tool_creation(self) -> None:
        @tool(scopes=["fs.read"])
        def my_tool(path: str) -> ToolResult:
            """Lit un fichier."""
            return ToolResult.ok(data=path)

        assert isinstance(my_tool, Tool)
        assert my_tool.name == "my_tool"
        assert my_tool.description == "Lit un fichier."
        assert my_tool.scopes == ("fs.read",)
        assert my_tool.accepts_context is False

    def test_custom_name_and_description(self) -> None:
        @tool(name="custom", description="Custom desc")
        def f(x: str) -> ToolResult:
            return ToolResult.ok()

        assert f.name == "custom"
        assert f.description == "Custom desc"

    def test_description_defaults_to_first_docstring_line(self) -> None:
        @tool()
        def f(x: str) -> ToolResult:
            """Première ligne.

            Suite du docstring.
            """
            return ToolResult.ok()

        assert f.description == "Première ligne."

    def test_ctx_detection(self) -> None:
        @tool()
        def f(path: str, ctx: ToolContext) -> ToolResult:
            return ToolResult.ok()

        assert f.accepts_context is True

    def test_schema_generation(self) -> None:
        @tool()
        def f(path: str, n: int = 5) -> ToolResult:
            """Test."""
            return ToolResult.ok()

        schema = f.parameters_schema
        assert schema["type"] == "object"
        assert "path" in schema["properties"]
        assert "n" in schema["properties"]
        assert "path" in schema.get("required", [])
        assert "n" not in schema.get("required", [])

    def test_to_llm_definition_format(self) -> None:
        @tool(scopes=["fs.read"])
        def read(path: str) -> ToolResult:
            """Read a file."""
            return ToolResult.ok()

        d = read.to_llm_definition()
        assert d["name"] == "read"
        assert d["description"] == "Read a file."
        assert "parameters" in d
        assert d["parameters"]["properties"]["path"]["type"] == "string"

    def test_function_still_callable_via_func_attribute(self) -> None:
        @tool()
        def f(x: str) -> ToolResult:
            return ToolResult.ok(data=x.upper())

        result = f.func(x="hello")
        assert result.success
        assert result.data == "HELLO"


# ---------------------------------------------------------------------------
# execute_tool_func — exécution avec timing et gestion d'erreurs
# ---------------------------------------------------------------------------


class TestExecuteToolFunc:
    async def test_executes_sync_function(self) -> None:
        @tool()
        def double(x: int) -> ToolResult:
            return ToolResult.ok(data=x * 2)

        r = await execute_tool_func(double, {"x": 5})
        assert r.success
        assert r.data == 10
        assert r.duration_s >= 0

    async def test_executes_async_function(self) -> None:
        @tool()
        async def double_async(x: int) -> ToolResult:
            return ToolResult.ok(data=x * 2)

        r = await execute_tool_func(double_async, {"x": 5})
        assert r.success
        assert r.data == 10

    async def test_injects_context_when_accepted(self) -> None:
        @tool()
        def use_ctx(ctx: ToolContext) -> ToolResult:
            return ToolResult.ok(data=ctx.call_id)

        ctx = ToolContext(call_id="abc")
        r = await execute_tool_func(use_ctx, {}, ctx=ctx)
        assert r.success
        assert r.data == "abc"

    async def test_does_not_inject_when_not_accepted(self) -> None:
        @tool()
        def no_ctx(x: int) -> ToolResult:
            return ToolResult.ok(data=x)

        r = await execute_tool_func(no_ctx, {"x": 1})
        assert r.success
        assert r.data == 1

    async def test_validates_arguments(self) -> None:
        @tool()
        def f(x: int) -> ToolResult:
            return ToolResult.ok()

        r = await execute_tool_func(f, {"x": "not an int"})
        assert not r.success
        assert r.error_type == "ValidationError"

    async def test_rejects_unknown_arguments(self) -> None:
        @tool()
        def f(x: int) -> ToolResult:
            return ToolResult.ok()

        r = await execute_tool_func(f, {"x": 1, "y": 2})
        assert not r.success
        assert r.error_type == "ValidationError"

    async def test_catches_unexpected_exception(self) -> None:
        @tool()
        def boom(x: int) -> ToolResult:
            raise ValueError("explicit boom")

        r = await execute_tool_func(boom, {"x": 1})
        assert not r.success
        assert r.error_type == "ValueError"
        assert "boom" in r.error

    async def test_non_toolresult_return_is_wrapped(self) -> None:
        """Si un tool retourne directement un str/dict, on l'enveloppe."""

        @tool()
        def f(x: int) -> ToolResult:
            return "raw value"  # type: ignore[return-value]

        r = await execute_tool_func(f, {"x": 1})
        assert r.success
        assert r.data == "raw value"

    async def test_duration_is_measured(self) -> None:
        import asyncio

        @tool()
        async def slow(x: int) -> ToolResult:
            await asyncio.sleep(0.01)
            return ToolResult.ok()

        r = await execute_tool_func(slow, {"x": 1})
        assert r.duration_s >= 0.01
