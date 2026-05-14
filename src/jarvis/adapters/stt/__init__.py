"""Adapter Speech-to-Text.

Stratégie :
- ``faster-whisper`` (CPU compatible, plus rapide que openai-whisper standard)
- Modèle ``base`` par défaut (~150 MB, multilingue, qualité décente)
- Pour meilleure qualité : ``small`` ou ``medium`` (plus lourd)

Lazy import → si ``faster-whisper`` pas installé, on retourne None proprement.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str | None
    duration_s: float


class STTAdapter(ABC):
    @abstractmethod
    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> TranscriptionResult:
        """Transcrit un buffer audio PCM 16-bit mono en texte."""

    async def transcribe_file(self, path: str | Path) -> TranscriptionResult:
        """Transcrit un fichier audio (wav, mp3, etc.)."""
        raise NotImplementedError

    async def aclose(self) -> None:
        pass


class NoOpSTTAdapter(STTAdapter):
    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> TranscriptionResult:
        return TranscriptionResult(text="", language=None, duration_s=0.0)


class WhisperSTTAdapter(STTAdapter):
    """Whisper local via faster-whisper.

    Args:
        model_size: 'tiny', 'base', 'small', 'medium', 'large'.
                    'base' = bon compromis qualité/vitesse sur CPU.
        device: 'cpu' (défaut) ou 'cuda' si GPU.
        compute_type: 'int8' (rapide CPU), 'float16' (GPU), 'float32' (qualité max).
    """

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = "fr",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            logger.info("Chargement Whisper model=%s device=%s...", self.model_size, self.device)
            self._model = WhisperModel(
                self.model_size, device=self.device, compute_type=self.compute_type
            )
            logger.info("Whisper chargé.")
        return self._model

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> TranscriptionResult:
        import asyncio
        import tempfile
        import wave

        # Écrit le buffer en WAV temp (Whisper lit depuis fichier ou ndarray)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = f.name
        try:
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)  # 16-bit
                w.setframerate(sample_rate)
                w.writeframes(audio_bytes)
            return await self.transcribe_file(path)
        finally:
            try:
                Path(path).unlink()
            except OSError:
                pass

    async def transcribe_file(self, path: str | Path) -> TranscriptionResult:
        import asyncio
        import time

        def _do():
            model = self._load()
            t0 = time.monotonic()
            segments, info = model.transcribe(
                str(path),
                language=self.language,
                beam_size=5,
            )
            text = " ".join(s.text.strip() for s in segments).strip()
            return TranscriptionResult(
                text=text,
                language=info.language,
                duration_s=time.monotonic() - t0,
            )
        return await asyncio.to_thread(_do)
