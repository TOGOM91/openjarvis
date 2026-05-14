"""Implémentation Playwright du BrowserAdapter.

Lazy-import : on ne tente d'importer playwright qu'au démarrage. Si
playwright n'est pas installé, on lève un ImportError clair.

Convention :
- Un seul browser, un seul context, un seul page (mode "agent unique
  qui contrôle une fenêtre"). Pour des cas multi-tabs avancés, on étendra.
- Headless par défaut (paramètre).
- L'utilisateur lance ``playwright install chromium`` une fois après
  l'install du package.
"""

from __future__ import annotations

import asyncio
from typing import Any

from jarvis.adapters.browser.base import BrowserAdapter, PageInfo


class PlaywrightBrowserAdapter(BrowserAdapter):
    """Adapter Playwright (Chromium par défaut)."""

    def __init__(
        self,
        headless: bool = True,
        browser_type: str = "chromium",
        user_agent: str | None = None,
    ) -> None:
        self.headless = headless
        self.browser_type = browser_type
        self.user_agent = user_agent
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        async with self._lock:
            if self._browser is not None:
                return
            try:
                from playwright.async_api import async_playwright
            except ImportError as e:  # pragma: no cover - dépend de l'install
                raise ImportError(
                    "playwright n'est pas installé. "
                    "Faire : pip install 'jarvis[browser]' puis "
                    "playwright install chromium"
                ) from e
            self._pw = await async_playwright().start()
            launcher = getattr(self._pw, self.browser_type)
            self._browser = await launcher.launch(headless=self.headless)
            ctx_args: dict[str, Any] = {}
            if self.user_agent:
                ctx_args["user_agent"] = self.user_agent
            self._context = await self._browser.new_context(**ctx_args)
            self._page = await self._context.new_page()

    async def stop(self) -> None:
        async with self._lock:
            try:
                if self._context is not None:
                    await self._context.close()
                if self._browser is not None:
                    await self._browser.close()
                if self._pw is not None:
                    await self._pw.stop()
            finally:
                self._page = None
                self._context = None
                self._browser = None
                self._pw = None

    async def navigate(self, url: str, *, wait_until: str = "load") -> PageInfo:
        await self._ensure_started()
        await self._page.goto(url, wait_until=wait_until)
        return await self.current_page()

    async def get_text(self, selector: str | None = None) -> str:
        await self._ensure_started()
        if selector is None:
            return await self._page.inner_text("body")
        loc = self._page.locator(selector)
        return await loc.inner_text()

    async def click(self, selector: str, *, timeout_ms: int = 5000) -> None:
        await self._ensure_started()
        await self._page.click(selector, timeout=timeout_ms)

    async def fill(self, selector: str, value: str, *, timeout_ms: int = 5000) -> None:
        await self._ensure_started()
        await self._page.fill(selector, value, timeout=timeout_ms)

    async def screenshot(self, full_page: bool = False) -> bytes:
        await self._ensure_started()
        return await self._page.screenshot(full_page=full_page)

    async def current_page(self) -> PageInfo:
        await self._ensure_started()
        return PageInfo(url=self._page.url, title=await self._page.title())

    async def eval_js(self, expression: str) -> Any:
        await self._ensure_started()
        return await self._page.evaluate(expression)

    async def _ensure_started(self) -> None:
        if self._page is None:
            await self.start()
