"""Adapter Text-to-Speech.

Stratégie :
- ``edge-tts`` (gratuit, voix neurales Microsoft Edge online)
- Voix française par défaut : ``fr-FR-DeniseNeural`` (féminine, naturelle)
- Autres : ``fr-FR-HenriNeural`` (masculin), ``fr-CA-SylvieNeural`` (Québec)
- Sortie : bytes MP3 → la GUI joue via QMediaPlayer ou pyaudio

Lazy import → si ``edge-tts`` pas installé, NoOpTTSAdapter retourne du
silence et un message.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SynthesisResult:
    audio_bytes: bytes
    format: str  # "mp3" ou "wav"
    voice: str
    duration_s: float


class TTSAdapter(ABC):
    @abstractmethod
    async def synthesize(self, text: str, voice: str | None = None) -> SynthesisResult:
        """Synthétise du texte en audio."""

    async def list_voices(self) -> list[dict]:
        return []

    async def aclose(self) -> None:
        pass


class NoOpTTSAdapter(TTSAdapter):
    async def synthesize(self, text: str, voice: str | None = None) -> SynthesisResult:
        return SynthesisResult(audio_bytes=b"", format="mp3", voice="noop", duration_s=0.0)


class EdgeTTSAdapter(TTSAdapter):
    """edge-tts : voix neurales Microsoft via le service Edge.

    Args:
        default_voice: voix par défaut. ``fr-FR-DeniseNeural`` est naturelle
                       et claire. Voir ``list_voices()`` pour les autres.
        rate: ``+0%`` (normal), ``+20%`` (rapide), ``-20%`` (lent).
        pitch: ``+0Hz`` (normal), ``+10Hz`` (aigu).
    """

    def __init__(
        self,
        default_voice: str = "fr-FR-DeniseNeural",
        rate: str = "+0%",
        pitch: str = "+0Hz",
    ) -> None:
        self.default_voice = default_voice
        self.rate = rate
        self.pitch = pitch

    async def synthesize(self, text: str, voice: str | None = None) -> SynthesisResult:
        import time
        import edge_tts

        v = voice or self.default_voice
        t0 = time.monotonic()
        communicate = edge_tts.Communicate(text, v, rate=self.rate, pitch=self.pitch)
        buf = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        return SynthesisResult(
            audio_bytes=bytes(buf),
            format="mp3",
            voice=v,
            duration_s=time.monotonic() - t0,
        )

    async def list_voices(self) -> list[dict]:
        import edge_tts
        voices = await edge_tts.list_voices()
        # Filtre français
        return [v for v in voices if v.get("Locale", "").startswith("fr")]
