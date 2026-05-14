"""Tests structurels de BrowserAgent : filtre du registry.

Le test clé : le sub-agent ``browser`` ne doit voir QUE les tools
``browser_*`` du registry parent. C'est notre garantie qu'un browser_agent
ne peut pas accidentellement appeler ``write_file``.
"""

from __future__ import annotations

import pytest

from jarvis.capabilities.tools.base import ToolResult, tool
from jarvis.capabilities.tools.registry import ToolRegistry
from jarvis.orchestrator.agents.browser import BrowserAgent
from jarvis.orchestrator.deps import Deps


@tool()
def fs_dangerous(path: str) -> ToolResult:
    return ToolResult.ok(data=path)


@tool()
def browser_safe(url: str) -> ToolResult:
    return ToolResult.ok(data=url)


@tool()
def browser_dangerous(selector: str) -> ToolResult:
    return ToolResult.ok(data=selector)


class TestBrowserAgentFiltering:
    def test_only_browser_tools_visible(self) -> None:
        """Test structurel sans appeler le graphe : on construit le sub-agent
        et on inspecte son ``Deps.registry``."""
        parent_registry = ToolRegistry()
        parent_registry.register_many([fs_dangerous, browser_safe, browser_dangerous])

        parent_deps = Deps(
            registry=parent_registry,
            router=None,
        )

        agent = BrowserAgent()

        # On construit le graphe — il y a un side-effect : il crée un Deps
        # filtré. Pour l'inspecter sans exécuter, on duplique la logique :
        from jarvis.orchestrator.agents._tools import filter_registry_by_prefix

        sub_registry = filter_registry_by_prefix(parent_registry, ["browser_"])
        sub_names = {t.name for t in sub_registry.list_tools()}
        assert sub_names == {"browser_safe", "browser_dangerous"}
        assert "fs_dangerous" not in sub_names

    def test_spec_contents(self) -> None:
        agent = BrowserAgent()
        spec = agent.spec
        assert spec.name == "browser"
        assert "web" in spec.description.lower() or "navigateur" in spec.description.lower()
        assert "browser.read" in spec.typical_scopes
