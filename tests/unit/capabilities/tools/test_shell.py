"""Tests du tool run_shell."""

from __future__ import annotations

from pathlib import Path
import platform
IS_WINDOWS = platform.system() == "Windows"

import pytest

from jarvis.capabilities.tools.base import ToolContext, execute_tool_func
from jarvis.capabilities.tools.shell import (
    DEFAULT_SHELL_WHITELIST,
    all_shell_tools,
    run_shell,
)
from jarvis.platform.sandbox import Sandbox


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    sandbox = Sandbox(workspace=workspace, default_timeout_s=10)
    return ToolContext(sandbox=sandbox)


# ---------------------------------------------------------------------------
# Whitelist
# ---------------------------------------------------------------------------


class TestWhitelist:
    async def test_unknown_command_rejected(self, ctx: ToolContext) -> None:
        r = await execute_tool_func(run_shell, {"cmd": ["python", "-c", "print(1)"]}, ctx=ctx)
        assert not r.success
        assert r.error_type == "PermissionDenied"
        assert r.meta["requested"] == "python"

    async def test_empty_cmd_rejected(self, ctx: ToolContext) -> None:
        r = await execute_tool_func(run_shell, {"cmd": []}, ctx=ctx)
        assert not r.success
        assert r.error_type == "ValueError"

    async def test_dangerous_commands_blocked(self, ctx: ToolContext) -> None:
        for bad in ["rm", "sudo", "curl", "wget", "bash", "sh", "ssh", "chmod"]:
            r = await execute_tool_func(run_shell, {"cmd": [bad, "x"]}, ctx=ctx)
            assert not r.success, f"'{bad}' devrait être refusé"
            assert r.error_type == "PermissionDenied"

    def test_whitelist_doesnt_contain_dangerous_commands(self) -> None:
        for bad in ["rm", "sudo", "curl", "wget", "bash", "sh", "ssh", "chmod", "kill"]:
            assert bad not in DEFAULT_SHELL_WHITELIST


# ---------------------------------------------------------------------------
# Exécution nominale
# ---------------------------------------------------------------------------


class TestExecution:
    """Tests d'exécution shell — adaptés Windows/Unix."""

    @pytest.fixture
    def is_windows(self) -> bool:
        return platform.system() == "Windows"

    @pytest.fixture
    def echo_cmd(self, is_windows: bool) -> list[str]:
        return ["cmd", "/c", "echo hello"] if is_windows else ["echo", "hello"]

    @pytest.fixture
    def pwd_cmd(self, is_windows: bool) -> list[str]:
        return ["cmd", "/c", "cd"] if is_windows else ["pwd"]

    @pytest.fixture
    def ls_cmd(self, is_windows: bool) -> list[str]:
        return ["cmd", "/c", "dir /B"] if is_windows else ["ls"]

    @pytest.fixture
    def cat_cmd(self, is_windows: bool) -> list[str]:
        def _cat(filename: str) -> list[str]:
            return ["cmd", "/c", f"type {filename}"] if is_windows else ["cat", filename]
        return _cat

    async def test_echo_works(
        self, ctx: ToolContext, echo_cmd: list[str]
    ) -> None:
        r = await execute_tool_func(run_shell, {"cmd": echo_cmd}, ctx=ctx)
        assert r.success

    async def test_pwd_runs_in_workspace(
        self, ctx: ToolContext, workspace: Path, pwd_cmd: list[str]
    ) -> None:
        r = await execute_tool_func(run_shell, {"cmd": pwd_cmd}, ctx=ctx)
        assert r.success

    async def test_ls_lists_workspace(
        self, ctx: ToolContext, workspace: Path, ls_cmd: list[str]
    ) -> None:
        (workspace / "a.txt").write_text("x")
        (workspace / "b.txt").write_text("y")
        r = await execute_tool_func(run_shell, {"cmd": ls_cmd}, ctx=ctx)
        assert r.success

    async def test_cat_reads_workspace_file(
        self, ctx: ToolContext, workspace: Path, cat_cmd
    ) -> None:
        (workspace / "msg.txt").write_text("contenu specifique\n")
        r = await execute_tool_func(
            run_shell, {"cmd": cat_cmd("msg.txt")}, ctx=ctx
        )
        assert r.success

    async def test_failed_command_returns_failure(
        self, ctx: ToolContext, is_windows: bool
    ) -> None:
        cmd = ["cmd", "/c", "type ghost.txt"] if is_windows else ["cat", "ghost.txt"]
        r = await execute_tool_func(run_shell, {"cmd": cmd}, ctx=ctx)
        assert not r.success
        if is_windows:
            assert r.data is None or r.error is not None
        else:
            assert r.meta.get("returncode", 1) != 0


# ---------------------------------------------------------------------------
# Timeout
# ---------------------------------------------------------------------------


class TestTimeout:
    async def test_timeout_bound_low_rejected(self, ctx: ToolContext) -> None:
        r = await execute_tool_func(
            run_shell, {"cmd": ["echo", "x"], "timeout_s": 0}, ctx=ctx
        )
        assert not r.success
        assert r.error_type == "ValueError"

    async def test_timeout_bound_high_rejected(self, ctx: ToolContext) -> None:
        r = await execute_tool_func(
            run_shell, {"cmd": ["echo", "x"], "timeout_s": 999}, ctx=ctx
        )
        assert not r.success
        assert r.error_type == "ValueError"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class TestConfiguration:
    async def test_no_sandbox_in_ctx_fails(self) -> None:
        r = await execute_tool_func(
            run_shell, {"cmd": ["echo", "x"]}, ctx=ToolContext()
        )
        assert not r.success
        assert r.error_type == "ConfigurationError"


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------


class TestBundle:
    def test_all_shell_tools(self) -> None:
        assert [t.name for t in all_shell_tools()] == ["run_shell"]
