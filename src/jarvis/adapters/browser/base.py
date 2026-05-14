"""Interface stable d'un adapter navigateur.

L'``BrowserAdapter`` est le contrat consommé par les tools L3. Les
implémentations concrètes (Playwright au MVP, Selenium plus tard) sont
interchangeables.

Convention :
- Toutes les méthodes sont async.
- Les sélecteurs sont des chaînes (CSS, ou syntaxe spécifique au backend
  passée en string — c'est à l'implémentation de la parser).
- Les screenshots sont retournés en bytes PNG. L'appelant peut les
  encoder en base64 pour la transmission ou les sauver.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PageInfo:
    """Snapshot de l'état actuel d'une page."""

    url: str
    title: str


class BrowserAdapter(ABC):
    """Contrat d'un adapter navigateur."""

    @abstractmethod
    async def start(self) -> None:
        """Démarre le browser. Idempotent."""

    @abstractmethod
    async def stop(self) -> None:
        """Ferme le browser. Idempotent."""

    @abstractmethod
    async def navigate(self, url: str, *, wait_until: str = "load") -> PageInfo:
        """Charge une URL. ``wait_until`` : 'load' | 'domcontentloaded' | 'networkidle'."""

    @abstractmethod
    async def get_text(self, selector: str | None = None) -> str:
        """Extrait le texte. None = tout le body."""

    @abstractmethod
    async def click(self, selector: str, *, timeout_ms: int = 5000) -> None:
        """Clique sur un élément."""

    @abstractmethod
    async def fill(self, selector: str, value: str, *, timeout_ms: int = 5000) -> None:
        """Remplit un champ de formulaire."""

    @abstractmethod
    async def screenshot(self, full_page: bool = False) -> bytes:
        """Capture l'écran en PNG."""

    @abstractmethod
    async def current_page(self) -> PageInfo:
        """Info de la page courante."""

    @abstractmethod
    async def eval_js(self, expression: str) -> Any:
        """Évalue une expression JS dans la page et retourne le résultat
        JSON-sérialisable. À utiliser avec prudence — on ne l'expose pas
        aux tools L3 par défaut (scope sensible)."""
