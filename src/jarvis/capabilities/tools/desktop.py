"""Tools desktop (clavier/souris/écran) exposés à l'agent.

Convention : l'adapter ``DesktopAdapter`` est injecté via
``ctx.extras["desktop"]``. Si absent, erreur de configuration claire.

Scopes :
- ``desktop.observe`` : screenshot, screen_size (lecture pure)
- ``desktop.control`` : click, type, hotkey (effets de bord — dangereux)
"""

from __future__ import annotations

import base64

from jarvis.capabilities.tools.base import Tool, ToolContext, ToolResult, tool
from jarvis.platform.permissions import Scopes


def _desktop_from_ctx(ctx: ToolContext):
    d = ctx.extras.get("desktop")
    if d is None:
        raise RuntimeError(
            "Aucun desktop adapter dans ctx.extras. "
            "L'orchestrateur doit l'injecter (clé 'desktop')."
        )
    return d


@tool(scopes=[Scopes.DESKTOP_OBSERVE])
async def desktop_screen_size(ctx: ToolContext) -> ToolResult:
    """Retourne la résolution de l'écran principal."""
    desktop = _desktop_from_ctx(ctx)
    size = await desktop.screen_size()
    return ToolResult.ok(
        data={"width": size.width, "height": size.height},
        width=size.width,
        height=size.height,
    )


@tool(scopes=[Scopes.DESKTOP_OBSERVE])
async def desktop_screenshot(
    ctx: ToolContext,
    x: int | None = None,
    y: int | None = None,
    width: int | None = None,
    height: int | None = None,
) -> ToolResult:
    """Capture d'écran (région optionnelle). Retourne PNG en base64."""
    desktop = _desktop_from_ctx(ctx)
    region = None
    if all(v is not None for v in (x, y, width, height)):
        region = (x, y, width, height)  # type: ignore[assignment]
    png_bytes = await desktop.capture_screen(region=region)
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return ToolResult.ok(
        data=b64,
        format="png_base64",
        bytes=len(png_bytes),
        region=region,
    )


@tool(scopes=[Scopes.DESKTOP_CONTROL])
async def desktop_click(
    x: int,
    y: int,
    ctx: ToolContext,
    button: str = "left",
) -> ToolResult:
    """Clique à une position absolue (pixels). Scope dangereux."""
    desktop = _desktop_from_ctx(ctx)
    if button not in ("left", "right", "middle"):
        return ToolResult.fail(
            f"button invalide : {button}", error_type="ValueError"
        )
    await desktop.click(x, y, button=button)
    return ToolResult.ok(data="clicked", x=x, y=y, button=button)


@tool(scopes=[Scopes.DESKTOP_CONTROL])
async def desktop_type_text(
    text: str,
    ctx: ToolContext,
    interval_s: float = 0.01,
) -> ToolResult:
    """Tape du texte au clavier. Scope dangereux."""
    desktop = _desktop_from_ctx(ctx)
    if interval_s < 0 or interval_s > 1.0:
        return ToolResult.fail(
            f"interval_s hors [0..1] : {interval_s}", error_type="ValueError"
        )
    await desktop.type_text(text, interval_s=interval_s)
    return ToolResult.ok(data="typed", chars=len(text))


@tool(scopes=[Scopes.DESKTOP_CONTROL])
async def desktop_press_key(key: str, ctx: ToolContext) -> ToolResult:
    """Appuie sur une touche nommée (enter, tab, escape, etc.)."""
    desktop = _desktop_from_ctx(ctx)
    await desktop.press_key(key)
    return ToolResult.ok(data="pressed", key=key)


@tool(scopes=[Scopes.DESKTOP_CONTROL])
async def desktop_hotkey(keys: list[str], ctx: ToolContext) -> ToolResult:
    """Combinaison de touches (ex: ['ctrl', 'c']). Scope dangereux."""
    desktop = _desktop_from_ctx(ctx)
    if not keys:
        return ToolResult.fail("keys vide", error_type="ValueError")
    await desktop.hotkey(*keys)
    return ToolResult.ok(data="hotkey", keys=keys)


def all_desktop_tools() -> list[Tool]:
    return [
        desktop_screen_size,
        desktop_screenshot,
        desktop_click,
        desktop_type_text,
        desktop_press_key,
        desktop_hotkey,
    ]
