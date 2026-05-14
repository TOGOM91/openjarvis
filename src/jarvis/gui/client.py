"""Client HTTP de la gateway Jarvis.

Cette couche est totalement indépendante de Qt — elle peut être testée
avec respx sans aucune dépendance GUI.

Convention :
- Async-only (la GUI utilisera qasync pour les piloter).
- Une instance = une connexion (réutilise un httpx.AsyncClient).
- Erreurs HTTP/réseau remontent via des exceptions typées.
- Le streaming WS est exposé via ``stream_chat()`` qui itère sur des
  dicts JSON (les events sérialisés du backend).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import httpx
import websockets

from jarvis.platform.errors import JarvisError


class JarvisClientError(JarvisError):
    """Erreur de communication avec la gateway Jarvis."""


@dataclass(frozen=True)
class ChatResult:
    """Résultat d'un appel /chat ou /chat/confirm.

    On unwrappe le JSON dans une dataclass pour découpler la GUI de la
    forme exacte de l'API (qui peut évoluer).
    """

    status: str  # "completed" | "confirmation_required" | "failed"
    session_id: str
    final_answer: str | None
    actions: list[dict[str, Any]]
    iterations: int
    resume_token: str | None
    confirmation: dict[str, Any] | None
    errors: list[str]

    @property
    def needs_confirmation(self) -> bool:
        return self.status == "confirmation_required"

    @property
    def is_done(self) -> bool:
        return self.status in ("completed", "failed")

    @classmethod
    def from_json(cls, data: dict) -> ChatResult:
        return cls(
            status=data["status"],
            session_id=data["session_id"],
            final_answer=data.get("final_answer"),
            actions=data.get("actions", []),
            iterations=data.get("iterations", 0),
            resume_token=data.get("resume_token"),
            confirmation=data.get("confirmation"),
            errors=data.get("errors", []),
        )


class JarvisClient:
    """Client HTTP async de la gateway.

    Args:
        base_url: URL racine du serveur Jarvis.
        timeout_s: timeout des requêtes HTTP en secondes.
        token: token Bearer optionnel pour l'auth API. Ajouté au header
            ``Authorization`` de toutes les requêtes HTTP, et aussi
            inséré dans l'URL WebSocket comme header personnalisé.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        timeout_s: float = 300.0,
        token: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        headers: dict[str, str] = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout_s,
            headers=headers,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    # ---------------------- Chat ------------------------------------------
    async def chat(
        self,
        intent: str,
        session_id: str | None = None,
        max_iterations: int = 5,
    ) -> ChatResult:
        """Lance un cycle d'agent."""
        payload = {"intent": intent, "max_iterations": max_iterations}
        if session_id:
            payload["session_id"] = session_id
        try:
            resp = await self._client.post("/chat", json=payload)
        except httpx.HTTPError as e:
            raise JarvisClientError(f"Erreur réseau : {e}") from e

        if resp.status_code >= 400:
            raise JarvisClientError(
                f"HTTP {resp.status_code} : {resp.text[:200]}",
                context={"status": resp.status_code},
            )
        return ChatResult.from_json(resp.json())

    async def confirm(self, resume_token: str, decision: str) -> ChatResult:
        """Reprend un cycle après confirmation utilisateur."""
        if decision not in ("accepted", "rejected"):
            raise ValueError(f"decision doit être accepted|rejected, pas {decision}")
        try:
            resp = await self._client.post(
                "/chat/confirm",
                json={"resume_token": resume_token, "decision": decision},
            )
        except httpx.HTTPError as e:
            raise JarvisClientError(f"Erreur réseau : {e}") from e

        if resp.status_code == 410:
            raise JarvisClientError(
                "Resume token expiré ou inconnu",
                context={"status": 410},
            )
        if resp.status_code >= 400:
            raise JarvisClientError(
                f"HTTP {resp.status_code} : {resp.text[:200]}",
                context={"status": resp.status_code},
            )
        return ChatResult.from_json(resp.json())

    # ---------------------- Tools -----------------------------------------
    async def list_tools(
        self, session_id: str | None = None
    ) -> list[dict[str, Any]]:
        params = {"session_id": session_id} if session_id else {}
        resp = await self._client.get("/tools", params=params)
        resp.raise_for_status()
        return resp.json()["tools"]

    # ---------------------- Memory ----------------------------------------
    async def search_memory(
        self,
        query: str = "",
        tags: list[str] | None = None,
        limit: int = 10,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"query": query, "limit": limit}
        if tags:
            params["tags"] = tags
        if session_id:
            params["session_id"] = session_id
        resp = await self._client.get("/memory/search", params=params)
        resp.raise_for_status()
        return resp.json()["hits"]

    async def delete_memory(self, record_id: str) -> bool:
        resp = await self._client.delete(f"/memory/{record_id}")
        if resp.status_code == 404:
            return False
        resp.raise_for_status()
        return resp.json().get("deleted", False)

    # ---------------------- Admin -----------------------------------------
    async def health(self) -> dict[str, Any]:
        resp = await self._client.get("/health")
        resp.raise_for_status()
        return resp.json()

    async def list_sessions(self) -> list[dict[str, Any]]:
        resp = await self._client.get("/sessions")
        resp.raise_for_status()
        return resp.json()["sessions"]

    # ---------------------- Voice -----------------------------------------
    async def transcribe(self, audio_bytes: bytes, filename: str = "audio.wav") -> dict:
        """Envoie un audio au backend pour transcription. Retourne {text, language, duration_s}."""
        files = {"audio": (filename, audio_bytes, "audio/wav")}
        resp = await self._client.post("/voice/transcribe", files=files)
        if resp.status_code == 503:
            raise JarvisClientError("STT non configuré côté serveur")
        resp.raise_for_status()
        return resp.json()

    async def synthesize(self, text: str, voice: str | None = None) -> bytes:
        """Synthétise du texte en audio MP3 (bytes)."""
        body: dict[str, Any] = {"text": text}
        if voice:
            body["voice"] = voice
        resp = await self._client.post("/voice/synthesize", json=body)
        if resp.status_code == 503:
            raise JarvisClientError("TTS non configuré côté serveur")
        resp.raise_for_status()
        return resp.content

    # ---------------------- Streaming -------------------------------------
    async def stream_chat(
        self,
        intent: str,
        session_id: str | None = None,
        max_iterations: int = 5,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream les events d'un cycle d'agent via WebSocket.

        Yield des dicts JSON correspondant aux Pydantic events serveur.
        Itère jusqu'à recevoir un event ``done``, puis ferme la connexion.

        Le caller peut consommer comme :

            async for ev in client.stream_chat("intent"):
                if ev["type"] == "step_completed":
                    ...
                if ev["type"] == "done":
                    # event final, l'itération va se terminer
                    ...

        Raises:
            JarvisClientError: si la connexion échoue ou se ferme avant
                un event ``done``.
        """
        ws_url = self._build_ws_url(intent, session_id, max_iterations)
        extra_headers: list[tuple[str, str]] | None = None
        if self.token:
            extra_headers = [("Authorization", f"Bearer {self.token}")]
        try:
            async with websockets.connect(
                ws_url,
                max_size=10 * 1024 * 1024,
                additional_headers=extra_headers,
            ) as ws:
                async for raw in ws:
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8")
                    try:
                        event = json.loads(raw)
                    except json.JSONDecodeError as e:
                        raise JarvisClientError(
                            f"Event JSON invalide : {e}"
                        ) from e
                    yield event
                    if event.get("type") == "done":
                        return
        except (
            websockets.exceptions.ConnectionClosedError,
            websockets.exceptions.InvalidStatusCode,
            OSError,
        ) as e:
            raise JarvisClientError(f"WS error : {e}") from e

    def _build_ws_url(
        self, intent: str, session_id: str | None, max_iterations: int
    ) -> str:
        """Construit l'URL WS à partir de la base_url HTTP."""
        # http://host:port → ws://host:port
        scheme_base = self.base_url
        if scheme_base.startswith("https://"):
            ws_base = "wss://" + scheme_base[len("https://"):]
        elif scheme_base.startswith("http://"):
            ws_base = "ws://" + scheme_base[len("http://"):]
        else:
            ws_base = scheme_base  # déjà ws/wss
        params: dict[str, Any] = {
            "intent": intent,
            "max_iterations": max_iterations,
        }
        if session_id:
            params["session_id"] = session_id
        return f"{ws_base}/chat/stream?{urlencode(params)}"
