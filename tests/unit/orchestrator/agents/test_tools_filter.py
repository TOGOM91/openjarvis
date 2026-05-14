"""Tests du filtrage de ToolRegistry pour sub-agents."""

from __future__ import annotations

import pytest

from jarvis.capabilities.tools.base import ToolResult, tool
from jarvis.capabilities.tools.registry import ToolRegistry
from jarvis.orchestrator.agents._tools import (
    filter_registry_by_names,
    filter_registry_by_prefix,
)


@tool()
def fs_read(path: str) -> ToolResult:
    """stub fs read."""
    return ToolResult.ok(data=path)


@tool()
def fs_write(path: str, content: str) -> ToolResult:
    return ToolResult.ok(data=path)


@tool()
def browser_navigate(url: str) -> ToolResult:
    return ToolResult.ok(data=url)


@tool()
def browser_click(selector: str) -> ToolResult:
    return ToolResult.ok(data=selector)


@pytest.fixture
def parent() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register_many([fs_read, fs_write, browser_navigate, browser_click])
    return reg


class TestFilterByNames:
    def test_keeps_only_listed(self, parent: ToolRegistry) -> None:
        sub = filter_registry_by_names(parent, ["fs_read", "browser_click"])
        names = {t.name for t in sub.list_tools()}
        assert names == {"fs_read", "browser_click"}

    def test_unknown_name_ignored(self, parent: ToolRegistry) -> None:
        sub = filter_registry_by_names(parent, ["fs_read", "ghost"])
        assert {t.name for t in sub.list_tools()} == {"fs_read"}

    def test_shares_deps(self, parent: ToolRegistry) -> None:
        sub = filter_registry_by_names(parent, ["fs_read"])
        assert sub.checker is parent.checker
        assert sub.audit is parent.audit
        assert sub.sandbox is parent.sandbox


class TestFilterByPrefix:
    def test_browser_prefix(self, parent: ToolRegistry) -> None:
        sub = filter_registry_by_prefix(parent, ["browser_"])
        names = {t.name for t in sub.list_tools()}
        assert names == {"browser_navigate", "browser_click"}

    def test_fs_prefix(self, parent: ToolRegistry) -> None:
        sub = filter_registry_by_prefix(parent, ["fs_"])
        names = {t.name for t in sub.list_tools()}
        assert names == {"fs_read", "fs_write"}

    def test_no_match_returns_empty(self, parent: ToolRegistry) -> None:
        sub = filter_registry_by_prefix(parent, ["nothing_"])
        assert sub.list_tools() == []

    def test_multiple_prefixes(self, parent: ToolRegistry) -> None:
        sub = filter_registry_by_prefix(parent, ["browser_", "fs_read"])
        names = {t.name for t in sub.list_tools()}
        # fs_read matche "fs_read" comme préfixe → tous les fs_ matchent
        assert "browser_navigate" in names
        assert "fs_read" in names
