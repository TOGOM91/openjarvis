"""Interface OCR.

Le contrat ``OCRAdapter`` permet de swapper PaddleOCR ↔ Tesseract ↔ EasyOCR
sans toucher au code des tools. Au MVP, on fournit :

- ``OCRAdapter`` (ABC)
- ``NoOpOCRAdapter`` qui retourne toujours un résultat vide. Utile pour
  les tests et pour l'environnement minimum.

L'implémentation PaddleOCR viendra plus tard quand on en aura vraiment
besoin (étape 8 bis ou 9). En attendant, on peut utiliser un modèle vision
(Qwen2-VL) pour faire l'OCR "implicite" via le LLM lui-même — c'est
souvent suffisant.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class OCRTextBox:
    """Une zone de texte détectée."""

    text: str
    # Bounding box : (x, y, width, height) en pixels
    bbox: tuple[int, int, int, int]
    confidence: float = 1.0


@dataclass(frozen=True)
class OCRResult:
    """Résultat complet d'une OCR."""

    boxes: list[OCRTextBox]
    full_text: str

    @classmethod
    def empty(cls) -> OCRResult:
        return cls(boxes=[], full_text="")


class OCRAdapter(ABC):
    """Contrat d'un adapter OCR."""

    @abstractmethod
    async def extract(self, image_bytes: bytes) -> OCRResult:
        """Extrait le texte d'une image (PNG/JPEG bytes)."""


class NoOpOCRAdapter(OCRAdapter):
    """Implémentation no-op : retourne toujours un résultat vide.

    Utile quand on n'a pas besoin d'OCR mais que le système attend un
    adapter (cf. ScreenObserver qui en accepte un en injection).
    """

    async def extract(self, image_bytes: bytes) -> OCRResult:
        return OCRResult.empty()
