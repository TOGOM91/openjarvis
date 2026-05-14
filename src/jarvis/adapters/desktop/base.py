"""Interface stable d'un adapter desktop (clavier/souris/écran).

L'``DesktopAdapter`` est intentionnellement minimal au MVP. Il expose juste
ce dont les tools L3 ont besoin pour piloter le PC. Une implémentation
PyAutoGUI couvre Linux/Mac, une implémentation pywinauto plus poussée
viendra pour Windows.

Convention :
- Coordonnées en pixels écran (origine en haut-gauche).
- ``capture_screen`` retourne du PNG bytes.
- Pas d'opération bloquante au top-level : tout est async (les
  implémentations sync seront wrappées via ``asyncio.to_thread``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ScreenSize:
    width: int
    height: int


class DesktopAdapter(ABC):
    """Contrat d'un adapter desktop."""

    @abstractmethod
    async def screen_size(self) -> ScreenSize:
        """Taille de l'écran principal en pixels."""

    @abstractmethod
    async def capture_screen(self, region: tuple[int, int, int, int] | None = None) -> bytes:
        """Capture d'écran en PNG.

        Args:
            region: (x, y, width, height) en pixels, ou None pour tout l'écran.
        """

    @abstractmethod
    async def move_mouse(self, x: int, y: int, duration_s: float = 0.0) -> None:
        """Déplace la souris à (x, y)."""

    @abstractmethod
    async def click(self, x: int, y: int, button: str = "left") -> None:
        """Clic à une position absolue. button : 'left' | 'right' | 'middle'."""

    @abstractmethod
    async def type_text(self, text: str, interval_s: float = 0.01) -> None:
        """Tape une chaîne via le clavier."""

    @abstractmethod
    async def press_key(self, key: str) -> None:
        """Appuie sur une touche nommée (ex: 'enter', 'tab', 'escape')."""

    @abstractmethod
    async def hotkey(self, *keys: str) -> None:
        """Combinaison de touches (ex: hotkey('ctrl', 'c'))."""
