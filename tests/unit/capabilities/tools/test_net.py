"""Tests du tool fetch_url."""

from __future__ import annotations

import httpx
import pytest
import respx

from jarvis.capabilities.tools.base import ToolContext, execute_tool_func
from jarvis.capabilities.tools.net import _strip_html, fetch_url


class TestStripHtml:
    def test_basic(self) -> None:
        assert "Hello world" in _strip_html("<p>Hello world</p>")

    def test_removes_scripts(self) -> None:
        html = "<p>Hi</p><script>alert(1)</script><p>Bye</p>"
        out = _strip_html(html)
        assert "alert" not in out
        assert "Hi" in out and "Bye" in out

    def test_entities(self) -> None:
        assert _strip_html("Tom &amp; Jerry") == "Tom & Jerry"


class TestFetchUrl:
    @respx.mock
    async def test_basic_get(self) -> None:
        respx.get("https://example.com").mock(
            return_value=httpx.Response(200, text="<p>Hello</p>",
                                        headers={"content-type": "text/html"})
        )
        r = await execute_tool_func(
            fetch_url, {"url": "https://example.com"}, ctx=ToolContext()
        )
        assert r.success
        assert "Hello" in r.data
        assert r.meta["status_code"] == 200

    @respx.mock
    async def test_invalid_url(self) -> None:
        r = await execute_tool_func(
            fetch_url, {"url": "ftp://x"}, ctx=ToolContext()
        )
        assert not r.success
        assert r.error_type == "ValueError"

    @respx.mock
    async def test_network_error(self) -> None:
        respx.get("https://broken.test").mock(side_effect=httpx.ConnectError("nope"))
        r = await execute_tool_func(
            fetch_url, {"url": "https://broken.test"}, ctx=ToolContext()
        )
        assert not r.success
        assert r.error_type == "NetworkError"

    @respx.mock
    async def test_truncation(self) -> None:
        respx.get("https://big.test").mock(
            return_value=httpx.Response(200, text="A" * 20000, headers={"content-type": "text/plain"})
        )
        r = await execute_tool_func(
            fetch_url, {"url": "https://big.test", "max_chars": 100, "strip_html": False},
            ctx=ToolContext()
        )
        assert r.success
        assert "tronqué" in r.data
        assert len(r.data) < 500
