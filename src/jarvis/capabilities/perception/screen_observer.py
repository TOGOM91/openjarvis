"""ScreenObserver — capture l'écran et produit une observation exploitable.

Combine un ``DesktopAdapter`` (pour la capture) et un ``OCRAdapter``
(pour extraire le texte). Le résultat est une ``ScreenObservation``
contenant :
- l'image en PNG bytes (utilisable pour envoyer à un modèle vision)
- le texte OCR extrait (utilisable pour un modèle textuel)
- les bounding boxes de texte (utiles pour le tool ``desktop_click`` qui
  veut cliquer sur "le bouton qui contient X").

L'observer fonctionne avec un ``NoOpOCRAdapter`` — dans ce cas, on a juste
l'image. C'est OK quand on utilise un modèle vision qui fait l'OCR
implicitement.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field

from jarvis.adapters.desktop.base import DesktopAdapter
from jarvis.adapters.vision.ocr import OCRAdapter, OCRResult


@dataclass(frozen=True)
class ScreenObservation:
    """Snapshot de l'écran à un instant t."""

    image_png: bytes
    width: int
    height: int
    ocr: OCRResult = field(default_factory=OCRResult.empty)

    @property
    def image_base64(self) -> str:
        return base64.b64encode(self.image_png).decode("ascii")

    @property
    def full_text(self) -> str:
        return self.ocr.full_text

    def find_text(self, needle: str, case_sensitive: bool = False) -> list:
        """Retourne les bounding boxes contenant ``needle``.

        Utile pour le pattern "trouve le bouton 'Connexion' puis clique
        au centre de sa bbox" — c'est ce que l'agent fait pour interagir
        avec des UIs natives.
        """
        if not needle:
            return []
        if case_sensitive:
            return [b for b in self.ocr.boxes if needle in b.text]
        n = needle.lower()
        return [b for b in self.ocr.boxes if n in b.text.lower()]


class ScreenObserver:
    """Assemble desktop adapter + OCR adapter pour produire des observations.

    Args:
        desktop: adapter de capture (PyAutoGUI au MVP).
        ocr: adapter d'OCR. ``NoOpOCRAdapter`` si on n'a pas besoin d'OCR
            (par ex. quand on envoie l'image à Qwen2-VL).
    """

    def __init__(self, desktop: DesktopAdapter, ocr: OCRAdapter) -> None:
        self.desktop = desktop
        self.ocr = ocr

    async def observe(
        self,
        region: tuple[int, int, int, int] | None = None,
        run_ocr: bool = True,
    ) -> ScreenObservation:
        """Capture l'écran (ou une région) et lance l'OCR si demandé."""
        image_png = await self.desktop.capture_screen(region=region)
        size = await self.desktop.screen_size()

        if region is not None:
            width, height = region[2], region[3]
        else:
            width, height = size.width, size.height

        ocr_result: OCRResult = OCRResult.empty()
        if run_ocr:
            ocr_result = await self.ocr.extract(image_png)

        return ScreenObservation(
            image_png=image_png,
            width=width,
            height=height,
            ocr=ocr_result,
        )
