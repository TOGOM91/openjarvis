"""Routes /voice — STT (transcribe) et TTS (synthesize).

Endpoints :
- POST /voice/transcribe (multipart audio) → {"text": "..."}
- POST /voice/synthesize {"text": "...", "voice": "..."} → audio/mpeg

STT et TTS sont optionnels — si non configurés (NoOp), retourne 503.
"""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/voice", tags=["voice"])


class TranscribeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    language: str | None = None
    duration_s: float


class SynthesizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=5000)
    voice: str | None = None


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(request: Request, audio: UploadFile = File(...)) -> TranscribeResponse:
    """Transcrit un fichier audio uploadé (multipart/form-data, champ 'audio').

    Formats supportés : .wav, .mp3, .m4a, .ogg (selon ffmpeg).
    """
    app_state = request.app.state.app_state
    stt = getattr(app_state, "stt", None)
    if stt is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="STT non configuré (voir settings.adapters.stt)",
        )

    audio_bytes = await audio.read()
    # On écrit dans un fichier temp et on appelle transcribe_file
    import tempfile
    from pathlib import Path
    suffix = Path(audio.filename or "audio").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(audio_bytes)
        path = f.name
    try:
        result = await stt.transcribe_file(path)
    finally:
        try:
            Path(path).unlink()
        except OSError:
            pass

    return TranscribeResponse(
        text=result.text,
        language=result.language,
        duration_s=result.duration_s,
    )


@router.post("/synthesize")
async def synthesize(payload: SynthesizeRequest, request: Request) -> Response:
    """Synthétise du texte en audio MP3."""
    app_state = request.app.state.app_state
    tts = getattr(app_state, "tts", None)
    if tts is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TTS non configuré (voir settings.adapters.tts)",
        )

    result = await tts.synthesize(payload.text, voice=payload.voice)
    media_type = "audio/mpeg" if result.format == "mp3" else "audio/wav"
    return Response(content=result.audio_bytes, media_type=media_type)


@router.get("/voices")
async def list_voices(request: Request) -> dict:
    """Liste les voix TTS disponibles."""
    app_state = request.app.state.app_state
    tts = getattr(app_state, "tts", None)
    if tts is None:
        return {"voices": []}
    return {"voices": await tts.list_voices()}
