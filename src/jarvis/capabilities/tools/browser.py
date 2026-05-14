"""Tools navigateur exposés à l'agent.

Convention : l'adapter ``BrowserAdapter`` est injecté via
``ctx.extras["browser"]``. Si absent, les tools retournent une erreur de
configuration plutôt que de crasher.

Scopes :
- ``browser.read``  : navigate, get_text, screenshot
- ``browser.write`` : click, fill (effets de bord) → dangereux
"""

from __future__ import annotations

import base64

from jarvis.capabilities.tools.base import Tool, ToolContext, ToolResult, tool
from jarvis.platform.permissions import Scopes


def _browser_from_ctx(ctx: ToolContext):
    b = ctx.extras.get("browser")
    if b is None:
        raise RuntimeError(
            "Aucun browser adapter dans ctx.extras. "
            "L'orchestrateur doit l'injecter (clé 'browser')."
        )
    return b


@tool(scopes=[Scopes.BROWSER_READ])
async def browser_navigate(
    url: str,
    ctx: ToolContext,
    wait_until: str = "load",
) -> ToolResult:
    """Charge une URL dans le navigateur. Retourne URL et titre de la page."""
    browser = _browser_from_ctx(ctx)
    info = await browser.navigate(url, wait_until=wait_until)
    return ToolResult.ok(
        data={"url": info.url, "title": info.title},
        title=info.title,
    )


@tool(scopes=[Scopes.BROWSER_READ])
async def browser_get_text(
    ctx: ToolContext,
    selector: str | None = None,
    max_chars: int = 10_000,
) -> ToolResult:
    """Extrait le texte de la page. ``selector`` CSS optionnel."""
    browser = _browser_from_ctx(ctx)
    text = await browser.get_text(selector=selector)
    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = True
    return ToolResult.ok(data=text, truncated=truncated, chars=len(text))


@tool(scopes=[Scopes.BROWSER_WRITE])
async def browser_click(
    selector: str,
    ctx: ToolContext,
    timeout_ms: int = 5000,
) -> ToolResult:
    """Clique sur un élément (CSS selector). Scope dangereux : effet de bord."""
    browser = _browser_from_ctx(ctx)
    await browser.click(selector, timeout_ms=timeout_ms)
    info = await browser.current_page()
    return ToolResult.ok(
        data="clicked",
        url=info.url,
        title=info.title,
    )


@tool(scopes=[Scopes.BROWSER_WRITE])
async def browser_fill(
    selector: str,
    value: str,
    ctx: ToolContext,
    timeout_ms: int = 5000,
) -> ToolResult:
    """Remplit un champ de formulaire."""
    browser = _browser_from_ctx(ctx)
    await browser.fill(selector, value, timeout_ms=timeout_ms)
    return ToolResult.ok(data="filled", selector=selector, chars=len(value))


@tool(scopes=[Scopes.BROWSER_READ])
async def browser_screenshot(
    ctx: ToolContext,
    full_page: bool = False,
) -> ToolResult:
    """Capture la page courante en PNG, retournée en base64."""
    browser = _browser_from_ctx(ctx)
    png_bytes = await browser.screenshot(full_page=full_page)
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return ToolResult.ok(
        data=b64,
        format="png_base64",
        bytes=len(png_bytes),
    )


@tool(scopes=[Scopes.BROWSER_READ])
async def browser_current_page(ctx: ToolContext) -> ToolResult:
    """Info de la page courante (URL, titre)."""
    browser = _browser_from_ctx(ctx)
    info = await browser.current_page()
    return ToolResult.ok(data={"url": info.url, "title": info.title})


def all_browser_tools() -> list[Tool]:
    return [
        browser_navigate,
        browser_get_text,
        browser_click,
        browser_fill,
        browser_screenshot,
        browser_current_page,
    ]
