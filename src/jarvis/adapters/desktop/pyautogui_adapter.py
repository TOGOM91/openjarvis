"""Implémentation PyAutoGUI du DesktopAdapter.

PyAutoGUI est cross-platform (Linux/Mac/Windows) mais limité par rapport
à pywinauto pour les fenêtres natives Windows. Au MVP c'est suffisant.

Note importante : PyAutoGUI est synchrone. On wrappe via
``asyncio.to_thread`` pour ne pas bloquer la loop. Les opérations sont
typiquement très rapides (10-100 ms), mais quand l'agent fait beaucoup
d'actions à la suite, c'est mieux pour la responsivité.

Sécurité : PyAutoGUI a un FAILSAFE — bouger la souris dans le coin haut-gauche
de l'écran avorte tout. On le laisse activé par défaut, c'est une bonne pratique.
"""

from __future__ import annotations

import asyncio
from typing import Any

from jarvis.adapters.desktop.base import DesktopAdapter, ScreenSize


class PyAutoGUIDesktopAdapter(DesktopAdapter):
    """Adapter desktop basé sur PyAutoGUI."""

    def __init__(self, failsafe: bool = True) -> None:
        try:
            import pyautogui
        except ImportError as e:  # pragma: no cover - dépend install
            raise ImportError(
                "pyautogui n'est pas installé. "
                "Faire : pip install 'jarvis[desktop]'"
            ) from e
        self._gui = pyautogui
        self._gui.FAILSAFE = failsafe

    async def screen_size(self) -> ScreenSize:
        size = await asyncio.to_thread(self._gui.size)
        return ScreenSize(width=size.width, height=size.height)

    async def capture_screen(
        self, region: tuple[int, int, int, int] | None = None
    ) -> bytes:
        import io

        img = await asyncio.to_thread(self._gui.screenshot, region=region)
        buf = io.BytesIO()
        await asyncio.to_thread(img.save, buf, "PNG")
        return buf.getvalue()

    async def move_mouse(self, x: int, y: int, duration_s: float = 0.0) -> None:
        await asyncio.to_thread(self._gui.moveTo, x, y, duration_s)

    async def click(self, x: int, y: int, button: str = "left") -> None:
        await asyncio.to_thread(self._gui.click, x, y, button=button)

    async def type_text(self, text: str, interval_s: float = 0.01) -> None:
        await asyncio.to_thread(self._gui.typewrite, text, interval_s)

    async def press_key(self, key: str) -> None:
        await asyncio.to_thread(self._gui.press, key)

    async def hotkey(self, *keys: str) -> None:
        await asyncio.to_thread(self._gui.hotkey, *keys)
