"""Tests des tools desktop avec un MockDesktopAdapter."""

from __future__ import annotations

import base64
from typing import Any

import pytest

from jarvis.adapters.desktop.base import DesktopAdapter, ScreenSize
from jarvis.capabilities.tools.base import ToolContext, execute_tool_func
from jarvis.capabilities.tools.desktop import (
    all_desktop_tools,
    desktop_click,
    desktop_hotkey,
    desktop_press_key,
    desktop_screen_size,
    desktop_screenshot,
    desktop_type_text,
)


class MockDesktopAdapter(DesktopAdapter):
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def screen_size(self) -> ScreenSize:
        return ScreenSize(width=1920, height=1080)

    async def capture_screen(self, region=None) -> bytes:
        self.calls.append(("capture", {"region": region}))
        return b"\x89PNG\r\n\x1a\nmock"

    async def move_mouse(self, x: int, y: int, duration_s: float = 0.0) -> None:
        self.calls.append(("move", {"x": x, "y": y}))

    async def click(self, x: int, y: int, button: str = "left") -> None:
        self.calls.append(("click", {"x": x, "y": y, "button": button}))

    async def type_text(self, text: str, interval_s: float = 0.01) -> None:
        self.calls.append(("type", {"text": text}))

    async def press_key(self, key: str) -> None:
        self.calls.append(("press", {"key": key}))

    async def hotkey(self, *keys: str) -> None:
        self.calls.append(("hotkey", {"keys": list(keys)}))


@pytest.fixture
def desktop() -> MockDesktopAdapter:
    return MockDesktopAdapter()


@pytest.fixture
def ctx(desktop: MockDesktopAdapter) -> ToolContext:
    return ToolContext(extras={"desktop": desktop})


class TestScreenSize:
    async def test_returns_dimensions(self, ctx) -> None:
        r = await execute_tool_func(desktop_screen_size, {}, ctx=ctx)
        assert r.success
        assert r.data == {"width": 1920, "height": 1080}


class TestScreenshot:
    async def test_full_screen(self, ctx, desktop) -> None:
        r = await execute_tool_func(desktop_screenshot, {}, ctx=ctx)
        assert r.success
        assert base64.b64decode(r.data).startswith(b"\x89PNG")
        # region=None doit être passé
        assert desktop.calls[0][1]["region"] is None

    async def test_with_region(self, ctx, desktop) -> None:
        r = await execute_tool_func(
            desktop_screenshot,
            {"x": 0, "y": 0, "width": 100, "height": 100},
            ctx=ctx,
        )
        assert r.success
        assert desktop.calls[0][1]["region"] == (0, 0, 100, 100)

    async def test_partial_region_ignored(self, ctx, desktop) -> None:
        # Si on ne passe que x et y sans width/height, on capture tout
        r = await execute_tool_func(
            desktop_screenshot, {"x": 0, "y": 0}, ctx=ctx
        )
        assert r.success
        assert desktop.calls[0][1]["region"] is None


class TestClick:
    async def test_basic_click(self, ctx, desktop) -> None:
        r = await execute_tool_func(
            desktop_click, {"x": 100, "y": 200}, ctx=ctx
        )
        assert r.success
        assert desktop.calls[0][0] == "click"
        assert desktop.calls[0][1]["button"] == "left"

    async def test_right_click(self, ctx, desktop) -> None:
        r = await execute_tool_func(
            desktop_click, {"x": 50, "y": 50, "button": "right"}, ctx=ctx
        )
        assert r.success
        assert desktop.calls[0][1]["button"] == "right"

    async def test_invalid_button_rejected(self, ctx) -> None:
        r = await execute_tool_func(
            desktop_click, {"x": 0, "y": 0, "button": "scroll"}, ctx=ctx
        )
        assert not r.success
        assert r.error_type == "ValueError"


class TestType:
    async def test_basic_type(self, ctx, desktop) -> None:
        r = await execute_tool_func(
            desktop_type_text, {"text": "hello world"}, ctx=ctx
        )
        assert r.success
        assert r.meta["chars"] == 11
        assert desktop.calls[0][0] == "type"

    async def test_interval_bounds(self, ctx) -> None:
        r = await execute_tool_func(
            desktop_type_text, {"text": "x", "interval_s": 2.0}, ctx=ctx
        )
        assert not r.success


class TestKeyboard:
    async def test_press_key(self, ctx, desktop) -> None:
        r = await execute_tool_func(
            desktop_press_key, {"key": "enter"}, ctx=ctx
        )
        assert r.success
        assert desktop.calls[0][1]["key"] == "enter"

    async def test_hotkey(self, ctx, desktop) -> None:
        r = await execute_tool_func(
            desktop_hotkey, {"keys": ["ctrl", "c"]}, ctx=ctx
        )
        assert r.success
        assert desktop.calls[0][1]["keys"] == ["ctrl", "c"]

    async def test_empty_hotkey_rejected(self, ctx) -> None:
        r = await execute_tool_func(desktop_hotkey, {"keys": []}, ctx=ctx)
        assert not r.success


class TestMissingAdapter:
    async def test_no_desktop_fails(self) -> None:
        ctx = ToolContext()
        r = await execute_tool_func(desktop_screen_size, {}, ctx=ctx)
        assert not r.success
        assert "desktop" in r.error.lower()


class TestBundle:
    def test_all_desktop_tools(self) -> None:
        names = {t.name for t in all_desktop_tools()}
        assert names == {
            "desktop_screen_size",
            "desktop_screenshot",
            "desktop_click",
            "desktop_type_text",
            "desktop_press_key",
            "desktop_hotkey",
        }
