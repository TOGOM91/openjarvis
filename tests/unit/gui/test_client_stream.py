"""Tests de stream_chat / _build_ws_url."""

from __future__ import annotations

import pytest

from jarvis.gui.client import JarvisClient


class TestBuildWsUrl:
    async def test_http_to_ws(self) -> None:
        c = JarvisClient("http://localhost:8000")
        try:
            url = c._build_ws_url("hi", None, 5)
            assert url.startswith("ws://localhost:8000/chat/stream?")
            assert "intent=hi" in url
            assert "max_iterations=5" in url
            assert "session_id" not in url  # None → pas inclus
        finally:
            await c.aclose()

    async def test_https_to_wss(self) -> None:
        c = JarvisClient("https://example.com")
        try:
            url = c._build_ws_url("hi", "s1", 3)
            assert url.startswith("wss://example.com/chat/stream?")
            assert "session_id=s1" in url
        finally:
            await c.aclose()

    async def test_url_encoded_intent(self) -> None:
        """Les caractères spéciaux doivent être encodés."""
        c = JarvisClient("http://x")
        try:
            url = c._build_ws_url("hello world & < >", None, 5)
            assert "hello+world" in url or "hello%20world" in url
        finally:
            await c.aclose()


# Note : tests d'intégration WS réels (avec server) sont dans
# tests/unit/gateway/routes/test_chat_stream.py côté serveur. On évite
# de monter un serveur dans les tests client pour rester rapide.
