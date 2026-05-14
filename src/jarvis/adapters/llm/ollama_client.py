"""Client Ollama implémentant l'interface ``LLMClient``.

API Ollama utilisée :
- ``POST /api/chat`` — chat completion avec format messages OpenAI-like.
- ``POST /api/embeddings`` — embeddings.
- ``GET /api/tags`` — liste des modèles installés.

Le streaming est NDJSON : un objet JSON par ligne, le dernier ayant ``done: true``.

Stratégie de retry :
- Retry exponentiel uniquement sur les erreurs réseau et 5xx (transient).
- Pas de retry sur 4xx (erreur client : c'est un bug, pas un transient).
- Pas de retry sur les timeouts en streaming (l'appelant a déjà consommé des chunks).
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from jarvis.adapters.llm.base import (
    EmbeddingResponse,
    FinishReason,
    GenerationOptions,
    LLMClient,
    LLMResponse,
    Message,
    Role,
    StreamChunk,
    TokenUsage,
    ToolCall,
)
from jarvis.platform.errors import LLMResponseError, LLMUnavailable


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_TIMEOUT_S = 120.0  # génération longue possible sur petits modèles
DEFAULT_CONNECT_TIMEOUT_S = 5.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_BASE_S = 0.5


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class OllamaClient(LLMClient):
    """Client Ollama async.

    Args:
        base_url: URL du serveur Ollama. Défaut ``http://localhost:11434``.
        default_model: modèle utilisé si aucun n'est spécifié dans l'appel.
        timeout_s: timeout total d'une requête (génération comprise).
        connect_timeout_s: timeout de connexion uniquement.
        max_retries: tentatives sur erreurs transient (connexion, 5xx).
        backoff_base_s: base du backoff exponentiel (0.5 → 0.5, 1, 2, 4…).
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        default_model: str = "qwen3:4b",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._default_model = default_model
        self._timeout_s = timeout_s
        self._connect_timeout_s = connect_timeout_s
        self._max_retries = max_retries
        self._backoff_base_s = backoff_base_s
        # Le client est créé paresseusement pour ne pas instancier de loop trop tôt
        self._client: httpx.AsyncClient | None = None

    @property
    def default_model(self) -> str:
        return self._default_model

    # ---------------------- API publique ----------------------------------
    async def generate(
        self,
        messages: list[Message],
        model: str | None = None,
        options: GenerationOptions | None = None,
    ) -> LLMResponse:
        model_name = model or self._default_model
        payload = self._build_chat_payload(model_name, messages, options, stream=False)
        started = time.monotonic()
        data = await self._post_json("/api/chat", payload)
        latency = time.monotonic() - started
        return self._parse_chat_response(data, model_name, latency)

    async def stream(
        self,
        messages: list[Message],
        model: str | None = None,
        options: GenerationOptions | None = None,
    ) -> AsyncIterator[StreamChunk]:
        # Note: ``async def`` qui retourne via ``yield`` → c'est bien un AsyncIterator
        model_name = model or self._default_model
        payload = self._build_chat_payload(model_name, messages, options, stream=True)
        async for chunk in self._stream_ndjson("/api/chat", payload, model_name):
            yield chunk

    async def embed(
        self, text: str, model: str | None = None
    ) -> EmbeddingResponse:
        model_name = model or self._default_model
        started = time.monotonic()
        data = await self._post_json(
            "/api/embeddings", {"model": model_name, "prompt": text}
        )
        latency = time.monotonic() - started
        vector = data.get("embedding")
        if not isinstance(vector, list) or not all(
            isinstance(x, (int, float)) for x in vector
        ):
            raise LLMResponseError(
                "Réponse embeddings invalide",
                context={"model": model_name, "got_keys": list(data.keys())},
            )
        return EmbeddingResponse(
            vector=[float(x) for x in vector],
            model=model_name,
            dimensions=len(vector),
            latency_s=latency,
        )

    async def list_models(self) -> list[str]:
        client = self._get_client()
        try:
            resp = await client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as e:
            raise LLMUnavailable(
                f"list_models échoué : {e}",
                context={"base_url": self.base_url},
            ) from e
        models = data.get("models", [])
        return [m["name"] for m in models if "name" in m]

    async def health_check(self) -> bool:
        try:
            client = self._get_client()
            resp = await client.get(f"{self.base_url}/api/tags")
            return resp.status_code < 500
        except (httpx.HTTPError, OSError):
            return False

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # ---------------------- HTTP helpers ----------------------------------
    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            timeout = httpx.Timeout(
                self._timeout_s, connect=self._connect_timeout_s
            )
            self._client = httpx.AsyncClient(timeout=timeout)
        return self._client

    async def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST JSON avec retry exponentiel sur erreurs transient."""
        url = f"{self.base_url}{path}"
        last_exc: Exception | None = None

        for attempt in range(self._max_retries):
            try:
                client = self._get_client()
                resp = await client.post(url, json=payload)
                if resp.status_code >= 500:
                    raise _TransientHTTPError(
                        f"{resp.status_code} {resp.text[:200]}",
                        status_code=resp.status_code,
                    )
                if resp.status_code >= 400:
                    # 4xx = bug client, pas de retry
                    raise LLMResponseError(
                        f"Erreur client {resp.status_code} : {resp.text[:300]}",
                        context={
                            "path": path,
                            "status": resp.status_code,
                            "model": payload.get("model"),
                        },
                    )
                return resp.json()
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout) as e:
                last_exc = e
            except _TransientHTTPError as e:
                last_exc = e
            # Backoff exponentiel
            await asyncio.sleep(self._backoff_base_s * (2**attempt))

        raise LLMUnavailable(
            f"Ollama injoignable après {self._max_retries} tentatives : {last_exc}",
            context={"base_url": self.base_url, "path": path},
        )

    async def _stream_ndjson(
        self,
        path: str,
        payload: dict[str, Any],
        model_name: str,
    ) -> AsyncIterator[StreamChunk]:
        """Stream NDJSON. Pas de retry — l'appelant gère."""
        url = f"{self.base_url}{path}"
        client = self._get_client()
        try:
            async with client.stream("POST", url, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                    raise LLMResponseError(
                        f"Stream {resp.status_code} : {body}",
                        context={"status": resp.status_code, "model": model_name},
                    )
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as e:
                        raise LLMResponseError(
                            f"NDJSON invalide : {e}",
                            context={"line": line[:200]},
                        ) from e
                    yield self._parse_stream_chunk(obj, model_name)
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout) as e:
            raise LLMUnavailable(
                f"Erreur stream Ollama : {e}",
                context={"base_url": self.base_url, "path": path},
            ) from e

    # ---------------------- Payload construction --------------------------
    @staticmethod
    def _build_chat_payload(
        model: str,
        messages: list[Message],
        options: GenerationOptions | None,
        stream: bool,
    ) -> dict[str, Any]:
        """Construit le body d'un /api/chat Ollama."""
        msg_payload = [_message_to_ollama(m) for m in messages]
        payload: dict[str, Any] = {
            "model": model,
            "messages": msg_payload,
            "stream": stream,
        }
        if options is None:
            return payload
        # Options modèle (température, etc.) → sous-objet "options"
        ollama_opts: dict[str, Any] = {}
        if options.temperature is not None:
            ollama_opts["temperature"] = options.temperature
        if options.top_p is not None:
            ollama_opts["top_p"] = options.top_p
        if options.top_k is not None:
            ollama_opts["top_k"] = options.top_k
        if options.max_tokens is not None:
            ollama_opts["num_predict"] = options.max_tokens
        if options.stop:
            ollama_opts["stop"] = options.stop
        if options.seed is not None:
            ollama_opts["seed"] = options.seed
        if ollama_opts:
            payload["options"] = ollama_opts
        if options.response_format == "json":
            payload["format"] = "json"
        if options.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in options.tools
            ]
        return payload

    # ---------------------- Parsing des réponses --------------------------
    @staticmethod
    def _parse_chat_response(
        data: dict[str, Any], model: str, latency_s: float
    ) -> LLMResponse:
        message = data.get("message") or {}
        content = message.get("content") or ""
        tool_calls = _parse_tool_calls(message.get("tool_calls"))
        finish = _map_finish_reason(data, bool(tool_calls))
        usage = TokenUsage(
            prompt_tokens=int(data.get("prompt_eval_count", 0) or 0),
            completion_tokens=int(data.get("eval_count", 0) or 0),
        )
        return LLMResponse(
            content=content,
            model=data.get("model", model),
            finish_reason=finish,
            tool_calls=tool_calls,
            usage=usage,
            latency_s=latency_s,
            raw_meta={
                k: data[k]
                for k in (
                    "total_duration",
                    "load_duration",
                    "prompt_eval_duration",
                    "eval_duration",
                )
                if k in data
            },
        )

    @staticmethod
    def _parse_stream_chunk(obj: dict[str, Any], model: str) -> StreamChunk:
        message = obj.get("message") or {}
        delta = message.get("content") or ""
        done = bool(obj.get("done"))
        tool_calls = _parse_tool_calls(message.get("tool_calls"))
        finish: FinishReason | None = None
        usage: TokenUsage | None = None
        if done:
            finish = _map_finish_reason(obj, bool(tool_calls))
            usage = TokenUsage(
                prompt_tokens=int(obj.get("prompt_eval_count", 0) or 0),
                completion_tokens=int(obj.get("eval_count", 0) or 0),
            )
        return StreamChunk(
            delta=delta,
            model=obj.get("model", model),
            finish_reason=finish,
            tool_calls=tool_calls,
            usage=usage,
        )


# ---------------------------------------------------------------------------
# Helpers de mapping
# ---------------------------------------------------------------------------


def _message_to_ollama(m: Message) -> dict[str, Any]:
    """Convertit un Message Jarvis vers le format attendu par /api/chat."""
    out: dict[str, Any] = {"role": m.role.value, "content": m.content}
    if m.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in m.tool_calls
        ]
    if m.role is Role.TOOL:
        if m.tool_call_id:
            out["tool_call_id"] = m.tool_call_id
        if m.name:
            out["name"] = m.name
    if m.images:
        # Ollama attend les images en base64 dans le champ "images" du message
        out["images"] = list(m.images)
    return out


def _parse_tool_calls(raw: Any) -> list[ToolCall]:
    """Convertit la liste tool_calls Ollama vers nos ToolCall."""
    if not raw:
        return []
    if not isinstance(raw, list):
        return []
    out: list[ToolCall] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        func = item.get("function") or {}
        name = func.get("name") or item.get("name")
        if not name:
            continue
        # Ollama renvoie 'arguments' soit comme dict, soit comme string JSON
        args_raw = func.get("arguments", item.get("arguments", {}))
        if isinstance(args_raw, str):
            try:
                args_dict = json.loads(args_raw) if args_raw else {}
            except json.JSONDecodeError:
                args_dict = {"_raw": args_raw}
        elif isinstance(args_raw, dict):
            args_dict = args_raw
        else:
            args_dict = {}
        tool_id = item.get("id") or f"call_{i}"
        out.append(ToolCall(id=str(tool_id), name=str(name), arguments=args_dict))
    return out


def _map_finish_reason(data: dict[str, Any], has_tool_calls: bool) -> FinishReason:
    if has_tool_calls:
        return FinishReason.TOOL_CALLS
    reason = data.get("done_reason")
    if reason == "length":
        return FinishReason.LENGTH
    if reason == "stop" or data.get("done") is True:
        return FinishReason.STOP
    return FinishReason.UNKNOWN


# ---------------------------------------------------------------------------
# Exception interne pour le retry — pas exposée
# ---------------------------------------------------------------------------


class _TransientHTTPError(Exception):
    """Erreur transient (5xx) — déclenche un retry."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code
