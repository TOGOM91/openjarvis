"""Tests des tools browser avec un MockBrowserAdapter (sans Playwright)."""

from __future__ import annotations

import base64
from typing import Any

import pytest

from jarvis.adapters.browser.base import BrowserAdapter, PageInfo
from jarvis.capabilities.tools.base import ToolContext, execute_tool_func
from jarvis.capabilities.tools.browser import (
    all_browser_tools,
    browser_click,
    browser_current_page,
    browser_fill,
    browser_get_text,
    browser_navigate,
    browser_screenshot,
)


# ---------------------------------------------------------------------------
# Mock adapter
# ---------------------------------------------------------------------------


class MockBrowserAdapter(BrowserAdapter):
    """Browser stub : retient les appels et retourne des résultats scriptés."""

    def __init__(self) -> None:
        self.started = False
        self.url = "about:blank"
        self.title = "Blank"
        self.page_text = "Hello world from mock"
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False

    async def navigate(self, url: str, *, wait_until: str = "load") -> PageInfo:
        self.calls.append(("navigate", {"url": url, "wait_until": wait_until}))
        self.url = url
        self.title = f"Title of {url}"
        return PageInfo(url=self.url, title=self.title)

    async def get_text(self, selector: str | None = None) -> str:
        self.calls.append(("get_text", {"selector": selector}))
        if selector:
            return f"text of {selector}"
        return self.page_text

    async def click(self, selector: str, *, timeout_ms: int = 5000) -> None:
        self.calls.append(("click", {"selector": selector}))

    async def fill(self, selector: str, value: str, *, timeout_ms: int = 5000) -> None:
        self.calls.append(("fill", {"selector": selector, "value": value}))

    async def screenshot(self, full_page: bool = False) -> bytes:
        self.calls.append(("screenshot", {"full_page": full_page}))
        # PNG header magique pour faire vrai
        return b"\x89PNG\r\n\x1a\nmock_image_data"

    async def current_page(self) -> PageInfo:
        return PageInfo(url=self.url, title=self.title)

    async def eval_js(self, expression: str) -> Any:
        return None


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def browser() -> MockBrowserAdapter:
    return MockBrowserAdapter()


@pytest.fixture
def ctx(browser: MockBrowserAdapter) -> ToolContext:
    return ToolContext(extras={"browser": browser})


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBrowserNavigate:
    async def test_basic_navigation(self, ctx, browser) -> None:
        r = await execute_tool_func(
            browser_navigate, {"url": "https://example.com"}, ctx=ctx
        )
        assert r.success
        assert r.data["url"] == "https://example.com"
        assert "example.com" in r.data["title"]
        assert browser.calls[0][0] == "navigate"


class TestBrowserGetText:
    async def test_full_body(self, ctx) -> None:
        r = await execute_tool_func(browser_get_text, {}, ctx=ctx)
        assert r.success
        assert "Hello world" in r.data
        assert r.meta["truncated"] is False

    async def test_with_selector(self, ctx) -> None:
        r = await execute_tool_func(
            browser_get_text, {"selector": "h1"}, ctx=ctx
        )
        assert r.success
        assert "h1" in r.data

    async def test_truncation(self, ctx, browser) -> None:
        browser.page_text = "x" * 50_000
        r = await execute_tool_func(
            browser_get_text, {"max_chars": 100}, ctx=ctx
        )
        assert len(r.data) == 100
        assert r.meta["truncated"] is True


class TestBrowserClickAndFill:
    async def test_click(self, ctx, browser) -> None:
        r = await execute_tool_func(
            browser_click, {"selector": "button#submit"}, ctx=ctx
        )
        assert r.success
        # On retrouve l'appel dans le mock
        click_calls = [c for c in browser.calls if c[0] == "click"]
        assert len(click_calls) == 1

    async def test_fill(self, ctx, browser) -> None:
        r = await execute_tool_func(
            browser_fill,
            {"selector": "input[name='email']", "value": "test@x.com"},
            ctx=ctx,
        )
        assert r.success
        assert r.meta["chars"] == 10
        fill_calls = [c for c in browser.calls if c[0] == "fill"]
        assert fill_calls[0][1]["value"] == "test@x.com"


class TestBrowserScreenshot:
    async def test_returns_base64(self, ctx) -> None:
        r = await execute_tool_func(browser_screenshot, {}, ctx=ctx)
        assert r.success
        # data doit être un base64 décodable
        decoded = base64.b64decode(r.data)
        assert decoded.startswith(b"\x89PNG")
        assert r.meta["format"] == "png_base64"
        assert r.meta["bytes"] > 0


class TestBrowserCurrentPage:
    async def test_returns_url_and_title(self, ctx, browser) -> None:
        # Préalable : on navigue pour avoir un url non vide
        await execute_tool_func(
            browser_navigate, {"url": "https://test.com"}, ctx=ctx
        )
        r = await execute_tool_func(browser_current_page, {}, ctx=ctx)
        assert r.success
        assert r.data["url"] == "https://test.com"


class TestMissingAdapter:
    async def test_no_browser_in_ctx_fails(self) -> None:
        ctx = ToolContext()
        r = await execute_tool_func(
            browser_navigate, {"url": "https://x.com"}, ctx=ctx
        )
        assert not r.success
        assert "browser" in r.error.lower()


class TestBundle:
    def test_all_browser_tools(self) -> None:
        names = {t.name for t in all_browser_tools()}
        assert names == {
            "browser_navigate",
            "browser_get_text",
            "browser_click",
            "browser_fill",
            "browser_screenshot",
            "browser_current_page",
        }
