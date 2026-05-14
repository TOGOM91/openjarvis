"""Tests des tools filesystem."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.capabilities.tools.base import ToolContext, execute_tool_func
from jarvis.capabilities.tools.filesystem import (
    all_filesystem_tools,
    delete_file,
    list_dir,
    read_file,
    write_file,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _FakeSettings:
    """Stub Settings minimal exposant settings.system.workspace."""

    class _System:
        def __init__(self, ws: Path) -> None:
            self.workspace = ws

    def __init__(self, ws: Path) -> None:
        self.system = self._System(ws)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    return ToolContext(settings=_FakeSettings(workspace))


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------


class TestReadFile:
    async def test_reads_existing_file(self, workspace: Path, ctx: ToolContext) -> None:
        (workspace / "hello.txt").write_text("bonjour", encoding="utf-8")
        r = await execute_tool_func(read_file, {"path": "hello.txt"}, ctx=ctx)
        assert r.success
        assert r.data == "bonjour"
        assert r.meta["path"] == "hello.txt"
        assert r.meta["truncated"] is False

    async def test_missing_file_fails(self, ctx: ToolContext) -> None:
        r = await execute_tool_func(read_file, {"path": "nope.txt"}, ctx=ctx)
        assert not r.success
        assert r.error_type == "FileNotFoundError"

    async def test_directory_rejected(
        self, workspace: Path, ctx: ToolContext
    ) -> None:
        (workspace / "sub").mkdir()
        r = await execute_tool_func(read_file, {"path": "sub"}, ctx=ctx)
        assert not r.success
        assert r.error_type == "IsADirectoryError"

    async def test_truncates_large_file(
        self, workspace: Path, ctx: ToolContext
    ) -> None:
        big = "x" * 10_000
        (workspace / "big.txt").write_text(big, encoding="utf-8")
        r = await execute_tool_func(
            read_file, {"path": "big.txt", "max_bytes": 100}, ctx=ctx
        )
        assert r.success
        assert len(r.data) == 100
        assert r.meta["truncated"] is True

    async def test_path_traversal_blocked(self, ctx: ToolContext) -> None:
        """Tentative de sortir du workspace via ../"""
        r = await execute_tool_func(
            read_file, {"path": "../../../etc/passwd"}, ctx=ctx
        )
        # Doit échouer en ToolExecutionError → wrappé en fail
        assert not r.success
        assert "workspace" in r.error.lower()

    async def test_absolute_path_outside_workspace_blocked(
        self, ctx: ToolContext
    ) -> None:
        r = await execute_tool_func(read_file, {"path": "/etc/passwd"}, ctx=ctx)
        assert not r.success
        assert "workspace" in r.error.lower()

    async def test_no_settings_in_ctx_fails(self) -> None:
        r = await execute_tool_func(
            read_file, {"path": "x"}, ctx=ToolContext()
        )
        assert not r.success


# ---------------------------------------------------------------------------
# write_file
# ---------------------------------------------------------------------------


class TestWriteFile:
    async def test_writes_new_file(self, workspace: Path, ctx: ToolContext) -> None:
        r = await execute_tool_func(
            write_file,
            {"path": "new.txt", "content": "hello"},
            ctx=ctx,
        )
        assert r.success
        assert (workspace / "new.txt").read_text() == "hello"
        assert r.meta["bytes_written"] == 5

    async def test_overwrites_existing(
        self, workspace: Path, ctx: ToolContext
    ) -> None:
        (workspace / "x.txt").write_text("old")
        r = await execute_tool_func(
            write_file, {"path": "x.txt", "content": "new"}, ctx=ctx
        )
        assert r.success
        assert (workspace / "x.txt").read_text() == "new"

    async def test_refuses_overwrite_when_false(
        self, workspace: Path, ctx: ToolContext
    ) -> None:
        (workspace / "x.txt").write_text("old")
        r = await execute_tool_func(
            write_file,
            {"path": "x.txt", "content": "new", "overwrite": False},
            ctx=ctx,
        )
        assert not r.success
        assert r.error_type == "FileExistsError"
        assert (workspace / "x.txt").read_text() == "old"

    async def test_creates_parents(
        self, workspace: Path, ctx: ToolContext
    ) -> None:
        r = await execute_tool_func(
            write_file,
            {"path": "deep/nested/file.txt", "content": "ok"},
            ctx=ctx,
        )
        assert r.success
        assert (workspace / "deep" / "nested" / "file.txt").read_text() == "ok"

    async def test_traversal_blocked(self, ctx: ToolContext) -> None:
        r = await execute_tool_func(
            write_file,
            {"path": "../escape.txt", "content": "leaked"},
            ctx=ctx,
        )
        assert not r.success
        assert "workspace" in r.error.lower()


# ---------------------------------------------------------------------------
# list_dir
# ---------------------------------------------------------------------------


class TestListDir:
    async def test_lists_root(
        self, workspace: Path, ctx: ToolContext
    ) -> None:
        (workspace / "a.txt").write_text("x")
        (workspace / "b.txt").write_text("yy")
        (workspace / "sub").mkdir()
        r = await execute_tool_func(list_dir, {"path": ""}, ctx=ctx)
        assert r.success
        names = {e["name"] for e in r.data}
        assert names == {"a.txt", "b.txt", "sub"}
        # Types
        by_name = {e["name"]: e for e in r.data}
        assert by_name["sub"]["type"] == "dir"
        assert by_name["a.txt"]["type"] == "file"
        assert by_name["b.txt"]["size"] == 2

    async def test_recursive(self, workspace: Path, ctx: ToolContext) -> None:
        (workspace / "sub").mkdir()
        (workspace / "sub" / "x.txt").write_text("y")
        r = await execute_tool_func(
            list_dir, {"path": "", "recursive": True}, ctx=ctx
        )
        names = {e["name"] for e in r.data}
        assert "sub" in names
        assert "sub/x.txt" in names or "sub\\x.txt" in names

    async def test_max_entries_truncates(
        self, workspace: Path, ctx: ToolContext
    ) -> None:
        for i in range(20):
            (workspace / f"f{i}.txt").write_text("x")
        r = await execute_tool_func(
            list_dir, {"path": "", "max_entries": 5}, ctx=ctx
        )
        assert r.success
        assert len(r.data) == 5
        assert r.meta["truncated"] is True

    async def test_missing_dir(self, ctx: ToolContext) -> None:
        r = await execute_tool_func(list_dir, {"path": "ghost"}, ctx=ctx)
        assert not r.success
        assert r.error_type == "FileNotFoundError"

    async def test_file_path_rejected(
        self, workspace: Path, ctx: ToolContext
    ) -> None:
        (workspace / "f.txt").write_text("x")
        r = await execute_tool_func(list_dir, {"path": "f.txt"}, ctx=ctx)
        assert not r.success
        assert r.error_type == "NotADirectoryError"


# ---------------------------------------------------------------------------
# delete_file
# ---------------------------------------------------------------------------


class TestDeleteFile:
    async def test_deletes_existing(
        self, workspace: Path, ctx: ToolContext
    ) -> None:
        target = workspace / "doomed.txt"
        target.write_text("bye")
        r = await execute_tool_func(delete_file, {"path": "doomed.txt"}, ctx=ctx)
        assert r.success
        assert not target.exists()

    async def test_missing_fails(self, ctx: ToolContext) -> None:
        r = await execute_tool_func(delete_file, {"path": "ghost.txt"}, ctx=ctx)
        assert not r.success
        assert r.error_type == "FileNotFoundError"

    async def test_directory_rejected(
        self, workspace: Path, ctx: ToolContext
    ) -> None:
        (workspace / "sub").mkdir()
        r = await execute_tool_func(delete_file, {"path": "sub"}, ctx=ctx)
        assert not r.success
        assert r.error_type == "IsADirectoryError"

    async def test_traversal_blocked(self, ctx: ToolContext) -> None:
        r = await execute_tool_func(delete_file, {"path": "../escape.txt"}, ctx=ctx)
        assert not r.success
        assert "workspace" in r.error.lower()


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------


class TestBundle:
    def test_all_filesystem_tools_count(self) -> None:
        tools = all_filesystem_tools()
        assert {t.name for t in tools} == {
            "read_file",
            "write_file",
            "list_dir",
            "delete_file",
        }
