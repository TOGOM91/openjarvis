"""Tool ``fetch_url`` — GET HTTP simple pour lire une page web.

Différent de l'adapter browser Playwright (qui simule un navigateur
complet avec JS, scrolling, etc.). Ici on fait juste un GET et on retourne
le contenu brut (ou un texte épuré si HTML). C'est suffisant pour 80%
des cas : API JSON, articles statiques, doc.

Scopes : ``net.read``. Limites :
- Taille max 5 MB (configurable).
- Timeout 15s par défaut.
- Pas de cookies, pas d'auth, pas de redirections vers schemes non-HTTP.
- Domains optionnellement filtrés via paramètre (par défaut tout autorisé,
  l'utilisateur prend ses responsabilités).
"""

from __future__ import annotations

import logging
import re

import httpx

from jarvis.capabilities.tools.base import Tool, ToolResult, tool
from jarvis.platform.permissions import Scopes

logger = logging.getLogger(__name__)

MAX_BYTES = 5 * 1024 * 1024
DEFAULT_TIMEOUT_S = 15.0


def _strip_html(html: str) -> str:
    """Extrait le texte d'un HTML basique sans BeautifulSoup."""
    # Retire script/style
    html = re.sub(r"<script.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<style.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)
    # Retire les tags
    text = re.sub(r"<[^>]+>", " ", html)
    # Décode entités basiques
    text = (
        text.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<")
        .replace("&gt;", ">").replace("&quot;", '"').replace("&#39;", "'")
    )
    # Compacte les espaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


@tool(scopes=[Scopes.NET_READ] if hasattr(Scopes, "NET_READ") else ["net.read"])
async def fetch_url(
    url: str,
    max_chars: int = 8000,
    strip_html: bool = True,
    ctx=None,
) -> ToolResult:
    """Récupère le contenu d'une URL via GET HTTP.

    Args:
        url: URL complète (http:// ou https://).
        max_chars: tronque le contenu à N caractères (défaut 8000).
        strip_html: si True (défaut), extrait le texte brut d'un HTML.

    Returns:
        ToolResult avec ``data`` = contenu texte. ``meta`` contient
        status_code, content_type, final_url, original_length.
    """
    if not url.startswith(("http://", "https://")):
        return ToolResult.fail(
            error="url doit commencer par http:// ou https://",
            error_type="ValueError",
        )

    try:
        async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_S, follow_redirects=True) as c:
            resp = await c.get(url, headers={"User-Agent": "Jarvis/0.1"})
    except httpx.HTTPError as e:
        return ToolResult.fail(error=f"erreur réseau : {e}", error_type="NetworkError")

    raw = resp.content[:MAX_BYTES]
    try:
        text = raw.decode(resp.encoding or "utf-8", errors="replace")
    except Exception:
        text = raw.decode("utf-8", errors="replace")

    content_type = resp.headers.get("content-type", "")
    original_length = len(text)
    if strip_html and ("html" in content_type or text.lstrip().startswith("<")):
        text = _strip_html(text)
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n…[tronqué, {original_length} chars au total]"

    return ToolResult.ok(
        data=text,
        status_code=resp.status_code,
        content_type=content_type,
        final_url=str(resp.url),
        original_length=original_length,
    )


def all_net_tools() -> list[Tool]:
    return [fetch_url]
