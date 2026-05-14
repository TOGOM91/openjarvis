"""Tests de la route /voice — sans dépendances STT/TTS réelles."""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from jarvis.gateway.app import create_app


@pytest.fixture
def sync_client(mock_app_state):
    app = create_app(app_state=mock_app_state)
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        yield c


class TestVoiceUnavailable:
    def test_transcribe_503_if_stt_missing(self, sync_client) -> None:
        files = {"audio": ("test.wav", b"\x00\x00", "audio/wav")}
        r = sync_client.post("/voice/transcribe", files=files)
        assert r.status_code == 503

    def test_synthesize_503_if_tts_missing(self, sync_client) -> None:
        r = sync_client.post("/voice/synthesize", json={"text": "bonjour"})
        assert r.status_code == 503

    def test_voices_empty_if_tts_missing(self, sync_client) -> None:
        r = sync_client.get("/voice/voices")
        assert r.status_code == 200
        assert r.json()["voices"] == []


class TestVoiceWithStub:
    def test_transcribe_with_stub(self, sync_client, mock_app_state) -> None:
        from jarvis.adapters.stt import NoOpSTTAdapter
        # Monkey patch un noop avec qq chose
        class FakeSTT:
            async def transcribe_file(self, path):
                from jarvis.adapters.stt import TranscriptionResult
                return TranscriptionResult(text="ceci est un test", language="fr", duration_s=0.1)
        mock_app_state.stt = FakeSTT()

        files = {"audio": ("test.wav", b"\x00\x00", "audio/wav")}
        r = sync_client.post("/voice/transcribe", files=files)
        assert r.status_code == 200
        data = r.json()
        assert data["text"] == "ceci est un test"
        assert data["language"] == "fr"

    def test_synthesize_with_stub(self, sync_client, mock_app_state) -> None:
        class FakeTTS:
            async def synthesize(self, text, voice=None):
                from jarvis.adapters.tts import SynthesisResult
                return SynthesisResult(
                    audio_bytes=b"FAKE_MP3_BYTES", format="mp3",
                    voice=voice or "default", duration_s=0.5,
                )
        mock_app_state.tts = FakeTTS()

        r = sync_client.post("/voice/synthesize", json={"text": "bonjour"})
        assert r.status_code == 200
        assert r.headers["content-type"] == "audio/mpeg"
        assert r.content == b"FAKE_MP3_BYTES"
