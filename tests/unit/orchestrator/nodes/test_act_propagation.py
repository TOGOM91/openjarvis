"""Tests de propagation des adapters depuis Deps vers ctx.extras dans act_node."""

from __future__ import annotations

import pytest

from jarvis.adapters.browser.base import BrowserAdapter, PageInfo
from jarvis.adapters.desktop.base import DesktopAdapter, ScreenSize
from jarvis.capabilities.memory.working import WorkingMemory
from jarvis.capabilities.tools.base import ToolResult, tool
from jarvis.capabilities.tools.registry import ToolRegistry
from jarvis.orchestrator.deps import Deps
from jarvis.orchestrator.nodes.act import act_node, _build_extras
from jarvis.orchestrator.state import AgentState, PlanStep


# ---------------------------------------------------------------------------
# Tools-sondes : capturent ce qu'ils voient dans ctx.extras
# ---------------------------------------------------------------------------


_captured_extras: dict = {}


@tool()
def probe_extras(ctx) -> ToolResult:
    """Capture les clés présentes dans ctx.extras dans une variable module-level
    pour permettre l'inspection en test (le summary du ToolResult est tronqué).
    """
    _captured_extras["keys"] = sorted(ctx.extras.keys())
    _captured_extras["browser"] = ctx.extras.get("browser")
    _captured_extras["desktop"] = ctx.extras.get("desktop")
    _captured_extras["memory_store"] = ctx.extras.get("memory_store")
    return ToolResult.ok(data="probed")


# ---------------------------------------------------------------------------
# Stubs minimaux
# ---------------------------------------------------------------------------


class StubBrowser(BrowserAdapter):
    async def start(self): pass
    async def stop(self): pass
    async def navigate(self, url, *, wait_until="load"): return PageInfo(url=url, title="t")
    async def get_text(self, selector=None): return ""
    async def click(self, selector, *, timeout_ms=5000): pass
    async def fill(self, selector, value, *, timeout_ms=5000): pass
    async def screenshot(self, full_page=False): return b""
    async def current_page(self): return PageInfo(url="", title="")
    async def eval_js(self, expression): return None


class StubDesktop(DesktopAdapter):
    async def screen_size(self): return ScreenSize(1920, 1080)
    async def capture_screen(self, region=None): return b""
    async def move_mouse(self, x, y, duration_s=0.0): pass
    async def click(self, x, y, button="left"): pass
    async def type_text(self, text, interval_s=0.01): pass
    async def press_key(self, key): pass
    async def hotkey(self, *keys): pass


# ---------------------------------------------------------------------------
# Tests _build_extras
# ---------------------------------------------------------------------------


class TestBuildExtras:
    def test_empty_deps_returns_empty(self) -> None:
        deps = Deps(registry=None, router=None)
        assert _build_extras(deps) == {}

    def test_memory_only(self) -> None:
        mem = WorkingMemory()
        deps = Deps(registry=None, router=None, memory=mem)
        extras = _build_extras(deps)
        assert extras == {"memory_store": mem}

    def test_all_adapters(self) -> None:
        mem = WorkingMemory()
        browser = StubBrowser()
        desktop = StubDesktop()
        observer = object()
        deps = Deps(
            registry=None, router=None,
            memory=mem, browser=browser, desktop=desktop,
            screen_observer=observer,
        )
        extras = _build_extras(deps)
        assert set(extras.keys()) == {
            "memory_store", "browser", "desktop", "screen_observer"
        }
        assert extras["browser"] is browser
        assert extras["desktop"] is desktop
        assert extras["screen_observer"] is observer


# ---------------------------------------------------------------------------
# Tests end-to-end via act_node
# ---------------------------------------------------------------------------


@pytest.fixture
def registry_with_probe() -> ToolRegistry:
    # Reset capture entre tests
    _captured_extras.clear()
    reg = ToolRegistry()
    reg.register(probe_extras)
    return reg


class TestActPropagates:
    async def test_no_adapters_no_extras(self, registry_with_probe) -> None:
        deps = Deps(registry=registry_with_probe, router=None)
        state = AgentState(
            intent="x",
            session_id="test",
            plan=[PlanStep(tool="probe_extras", arguments={})],
        )
        patch = await act_node(state, deps)
        assert patch["action_results"][0].success
        assert _captured_extras["keys"] == []

    async def test_memory_in_extras(self, registry_with_probe) -> None:
        mem = WorkingMemory()
        deps = Deps(
            registry=registry_with_probe, router=None,
            memory=mem,
        )
        state = AgentState(
            intent="x",
            session_id="test",
            plan=[PlanStep(tool="probe_extras", arguments={})],
        )
        patch = await act_node(state, deps)
        assert patch["action_results"][0].success
        assert _captured_extras["keys"] == ["memory_store"]
        assert _captured_extras["memory_store"] is mem

    async def test_browser_and_desktop_propagated(
        self, registry_with_probe
    ) -> None:
        browser = StubBrowser()
        desktop = StubDesktop()
        mem = WorkingMemory()
        deps = Deps(
            registry=registry_with_probe, router=None,
            memory=mem, browser=browser, desktop=desktop,
        )
        state = AgentState(
            intent="x",
            session_id="test",
            plan=[PlanStep(tool="probe_extras", arguments={})],
        )
        patch = await act_node(state, deps)
        assert patch["action_results"][0].success
        assert set(_captured_extras["keys"]) == {"memory_store", "browser", "desktop"}
        assert _captured_extras["browser"] is browser
        assert _captured_extras["desktop"] is desktop
