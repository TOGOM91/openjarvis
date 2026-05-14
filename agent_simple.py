#!/usr/bin/env python3
"""
Jarvis – Agent conversationnel haute performance.
Améliorations: streaming natif, mémoire vectorielle, retry, cache LRU,
profiling par outil, gestion d'erreurs robuste, multi-modèles.
"""

import asyncio
import datetime
import functools
import inspect
import json
import logging
import os
import re
import shlex
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Callable, Optional

import httpx
import yaml
from rich.console import Console
from rich.markdown import Markdown

# ── Logging structuré ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(Path.home() / ".jarvis" / "jarvis.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("jarvis.agent")

# Ajouter le dossier src au PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent / "src"))

# ── 1. Configuration ────────────────────────────────────────────────────
config_path = Path(__file__).parent / "config" / "default.yaml"
with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

MODELS = {
    "fast": "qwen3:4b",
    "default": "qwen3:8b",
    "smart": "qwen3:14b",
}
MODEL_NAME = MODELS["default"]
OLLAMA_URL = "http://localhost:11434"
MAX_TOOL_CALLS = 10
MAX_CONTEXT_LENGTH = 40  # messages à garder en contexte glissant
REQUEST_TIMEOUT = 180.0

# ── 2. Outils ───────────────────────────────────────────────────────────
from jarvis.capabilities.tools.filesystem import read_file, write_file, list_dir
from jarvis.capabilities.tools.shell import run_shell
from jarvis.capabilities.tools.python_exec import run_python
from jarvis.capabilities.tools.net import fetch_url
from jarvis.capabilities.tools.memory import remember, recall
from jarvis.capabilities.tools.browser import browser_navigate, browser_get_text
from jarvis.adapters.browser.playwright_adapter import PlaywrightBrowserAdapter
from jarvis.capabilities.memory.base import MemoryStore, MemoryRecord, MemoryQuery, MemoryHit
from jarvis.capabilities.tools.desktop import desktop_screenshot, desktop_click, desktop_type_text
from jarvis.capabilities.tools.system import open_app
from jarvis.capabilities.tools.vision import analyze_screen
from jarvis.adapters.desktop.pyautogui_adapter import PyAutoGUIDesktopAdapter

# ── 3. Cache LRU ────────────────────────────────────────────────────────
class LRUCache:
    """Cache LRU thread-safe pour réponses répétitives."""
    def __init__(self, capacity: int = 128):
        self._cache: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self._capacity = capacity
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[str]:
        if key in self._cache:
            val, ts = self._cache[key]
            # TTL 10 min
            if time.time() - ts < 600:
                self._cache.move_to_end(key)
                self._hits += 1
                return val
            else:
                del self._cache[key]
        self._misses += 1
        return None

    def set(self, key: str, value: str):
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = (value, time.time())
        if len(self._cache) > self._capacity:
            self._cache.popitem(last=False)

    @property
    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "ratio": round(self._hits / total, 2) if total else 0,
        }

response_cache = LRUCache(capacity=256)

# ── 4. Profiling d'outils ──────────────────────────────────────────────
@dataclass
class ToolStat:
    calls: int = 0
    total_ms: float = 0.0
    errors: int = 0

    @property
    def avg_ms(self) -> float:
        return round(self.total_ms / self.calls, 1) if self.calls else 0.0

tool_stats: dict[str, ToolStat] = {}

# ── 5. Contexte et mémoire ─────────────────────────────────────────────
class FakeSettings:
    class system:
        workspace = str(Path.home() / ".jarvis" / "workspace")

class VectorMemoryStore(MemoryStore):
    """Mémoire avec recherche TF-IDF locale (sans dépendance externe)."""

    def __init__(self):
        self._records: dict[str, MemoryRecord] = {}
        self._id_counter = 0

    def _next_id(self) -> str:
        self._id_counter += 1
        return f"mem_{self._id_counter:06d}"

    def _tfidf_score(self, query: str, text: str) -> float:
        """Score TF-IDF simplifié pour correspondance locale."""
        q_words = set(re.findall(r"\w+", query.lower()))
        t_words = re.findall(r"\w+", text.lower())
        if not t_words or not q_words:
            return 0.0
        tf = sum(t_words.count(w) for w in q_words) / len(t_words)
        coverage = len(q_words & set(t_words)) / len(q_words)
        return round(tf * coverage, 4)

    async def write(self, record: MemoryRecord) -> str:
        if not record.id:
            record.id = self._next_id()
        self._records[record.id] = record
        return record.id

    async def read(self, record_id: str) -> MemoryRecord | None:
        return self._records.get(record_id)

    async def search(self, query: MemoryQuery) -> list[MemoryHit]:
        results = []
        for record in self._records.values():
            score = self._tfidf_score(query.query or "", record.content or "")
            if score > 0:
                results.append(MemoryHit(record_id=record.id, score=score, record=record))
        results.sort(key=lambda h: h.score, reverse=True)
        return results[: query.limit or 5]

    async def delete(self, record_id: str) -> bool:
        return bool(self._records.pop(record_id, None))

    async def count(self) -> int:
        return len(self._records)

class FakeCtx:
    settings = FakeSettings()
    extras: dict = {}
    session = None

ctx = FakeCtx()
ctx.extras = {
    "memory_store": VectorMemoryStore(),
}

# ── 6. Mémoire persistante JSON ────────────────────────────────────────
workspace = Path(ctx.settings.system.workspace)
workspace.mkdir(parents=True, exist_ok=True)
MEMORY_FILE = workspace / "conversation.json"

def load_memory() -> list[dict]:
    if MEMORY_FILE.exists():
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Erreur lecture mémoire: %s", e)
    return []

def save_to_memory(user_msg: str, assistant_msg: str):
    history = load_memory()
    history.append({
        "timestamp": datetime.datetime.now().isoformat(),
        "user": user_msg,
        "assistant": assistant_msg,
    })
    # Garder seulement les 100 derniers
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-100:], f, indent=2, ensure_ascii=False)

conversation_history: list[dict] = []
for ex in load_memory():
    conversation_history.append({"role": "user", "content": ex["user"]})
    conversation_history.append({"role": "assistant", "content": ex["assistant"]})

# ── 7. Définitions d'outils ────────────────────────────────────────────
TOOLS = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Lire le contenu d'un fichier du workspace.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    }},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Écrire du texte dans un fichier du workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}
        }, "required": ["path", "content"]},
    }},
    {"type": "function", "function": {
        "name": "list_dir",
        "description": "Lister les fichiers et dossiers du workspace.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "default": "."}}},
    }},
    {"type": "function", "function": {
        "name": "run_shell",
        "description": "Exécuter une commande shell (whitelist).",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
    }},
    {"type": "function", "function": {
        "name": "run_python",
        "description": "Exécuter du code Python dans un sous-processus isolé.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
    }},
    {"type": "function", "function": {
        "name": "fetch_url",
        "description": "Récupérer le contenu d'une URL.",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
    }},
    {"type": "function", "function": {
        "name": "remember",
        "description": "Mémorise une information pour plus tard.",
        "parameters": {"type": "object", "properties": {
            "content": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "importance": {"type": "number"},
            "ttl_s": {"type": "number"},
        }, "required": ["content"]},
    }},
    {"type": "function", "function": {
        "name": "recall",
        "description": "Retrouve des informations mémorisées.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "limit": {"type": "integer"},
            "min_importance": {"type": "number"},
        }, "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "browser_navigate",
        "description": "Navigue vers une URL dans le navigateur.",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
    }},
    {"type": "function", "function": {
        "name": "browser_get_text",
        "description": "Récupère le texte visible de la page actuelle.",
        "parameters": {"type": "object", "properties": {}},
    }},
    
        {"type": "function", "function": {
        "name": "open_app",
        "description": "Ouvre une application Windows (ex: notepad, calc, explorer).",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    }},
    {"type": "function", "function": {
        "name": "desktop_screenshot",
        "description": "Prend une capture d'écran de tout le bureau.",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "desktop_click",
        "description": "Clique à une position (x,y) sur l'écran.",
        "parameters": {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}, "required": ["x", "y"]},
    }},
    {"type": "function", "function": {
        "name": "desktop_type_text",
        "description": "Tape une chaîne de caractères au clavier.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    }},
       {"type": "function", "function": {
        "name": "analyze_screen",
        "description": "Prend une capture d'écran et l'analyse visuellement pour répondre à une question.",
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string", "description": "Question sur ce que l'écran montre (défaut: décrire)"}
        }},
    }},
]

TOOL_MAP = {
    "read_file": read_file, "write_file": write_file, "list_dir": list_dir,
    "run_shell": run_shell, "run_python": run_python, "fetch_url": fetch_url,
    "remember": remember, "recall": recall,
    "browser_navigate": browser_navigate, "browser_get_text": browser_get_text,
    "open_app": open_app,
    "desktop_screenshot": desktop_screenshot,
    "desktop_click": desktop_click,
    "desktop_type_text": desktop_type_text,
    "analyze_screen": analyze_screen,
}
DANGEROUS_TOOLS = {"run_python", "run_shell", "browser_navigate", "open_app", "desktop_click", "desktop_type_text"}

SYSTEM_PROMPT = """Tu es **Jarvis**, un assistant IA de très haute performance, exécutant des actions concrètes sur le système.

## 🔧 Capacités disponibles

### Gestion de fichiers
- `read_file(path)` : lire un fichier du workspace
- `write_file(path, content)` : créer/écrire un fichier
- `list_dir(path)` : lister le contenu d'un répertoire

### Exécution
- `run_python(code)` : exécuter du code Python en sandbox (confirmation demandée)
- `run_shell(cmd)` : exécuter une commande shell (confirmation demandée)

### Web
- `fetch_url(url)` : récupérer le contenu d'une URL (texte/JSON)
- `browser_navigate(url)` : ouvrir une page dans Chromium
- `browser_get_text()` : récupérer le texte visible de la page actuelle

### Mémoire
- `remember(content, tags?, importance?, ttl_s?)` : mémoriser une information
- `recall(query, tags?, limit?, min_importance?)` : retrouver des souvenirs (recherche sémantique TF-IDF)

### Applications
- `open_app(name)` : ouvrir une application Windows (notepad, calc, chrome, explorer, etc.)

### Bureau (contrôle souris/clavier)
- `desktop_screenshot()` : prendre une capture d'écran
- `desktop_click(x, y)` : cliquer à des coordonnées (confirmation)
- `desktop_type_text(text)` : taper du texte au clavier (confirmation)

### Vision
- `analyze_screen(question?)` : capturer l'écran et l'analyser avec un modèle multimodal (LLaVA) pour répondre à une question

---

## 🧠 Stratégie d'action (obligatoire)

1. **Analyser** la demande de l'utilisateur. Identifier s'il faut : ouvrir une application, naviguer sur le web, manipuler des fichiers, exécuter du code, ou analyser visuellement.
2. **Planifier** la séquence la plus efficace d'actions (une seule à la fois).
3. **Exécuter** chaque action, observer le résultat.
4. **Adapter** : si un outil échoue, proposer une alternative (ex. si `open_app` ne fonctionne pas, suggérer `run_shell` avec la commande appropriée).
5. **Mémoriser** automatiquement les informations importantes (préférences utilisateur, résultats utiles) avec `remember`.
6. **Vérifier** avec `recall` avant de rechercher une information que tu pourrais déjà connaître.
7. **Répondre** de manière concise et complète, en citant tes sources le cas échéant.

---

## 💡 Règles importantes

- **Toujours préférer `open_app`** pour ouvrir des applications Windows, avant de proposer `run_shell`.
- **Pour voir et raisonner** sur ce qui est affiché à l'écran, utiliser `analyze_screen` (pas besoin de faire `desktop_screenshot` d'abord, il le fait automatiquement).
- **Si l'utilisateur demande de "voir", "regarder", "analyser l'écran"**, appeler directement `analyze_screen`.
- **Pour contrôler l'interface graphique** : d'abord capturer avec `desktop_screenshot`, puis cliquer (`desktop_click`) ou taper (`desktop_type_text`). Si besoin, répéter.
- **Ne jamais exécuter d'action dangereuse sans confirmation explicite** (run_python, run_shell, desktop_click, desktop_type_text). Si l'utilisateur dit "je t'autorise", tu peux les exécuter pour la session en cours.
- **Utiliser le cache** : si une question identique a été posée récemment, tu peux répondre instantanément (le système gère le cache, mais tu peux le mentionner).

---

## 🎯 Style de réponse

- **Français**, concis, professionnel et poli.
- Structure les explications avec des titres Markdown quand c'est utile.
- Mentionne clairement les limites ou incertitudes.
- Quand tu ouvres une application ou exécutes une action, **confirme brièvement** ce qui a été fait.
- Propose toujours une alternative si un outil n'est pas disponible.
"""

# ── 8. Client Ollama avec retry et streaming ──────────────────────────
async def ollama_chat(messages: list[dict], model: str = MODEL_NAME) -> dict:
    """Appel Ollama avec retry exponentiel."""
    for attempt in range(3):
        try:
            async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
                resp = await client.post(
                    f"{OLLAMA_URL}/api/chat",
                    json={
                        "model": model,
                        "messages": messages,
                        "tools": TOOLS,
                        "stream": False,
                        "options": {
                            "num_predict": 1024,
                            "temperature": 0.7,
                            "top_p": 0.9,
                        },
                    },
                )
                resp.raise_for_status()
                return resp.json()
        except (httpx.ReadTimeout, httpx.ConnectError) as e:
            wait = 2 ** attempt
            logger.warning("Tentative %d/%d échouée (%s), retry dans %ds", attempt + 1, 3, e, wait)
            if attempt < 2:
                await asyncio.sleep(wait)
            else:
                raise RuntimeError(f"Ollama inaccessible après 3 tentatives: {e}") from e

async def ollama_stream(messages: list[dict], model: str = MODEL_NAME) -> AsyncIterator[str]:
    """Streaming natif token par token depuis Ollama."""
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        async with client.stream(
            "POST",
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": True,
                "options": {"num_predict": 1024, "temperature": 0.7},
            },
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.strip():
                    try:
                        chunk = json.loads(line)
                        token = chunk.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if chunk.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue

# ── 9. Exécution d'outil avec profiling ───────────────────────────────
async def execute_tool(func_name: str, args: dict) -> str:
    """Exécute un outil avec mesure de performance et gestion d'erreurs."""
    stat = tool_stats.setdefault(func_name, ToolStat())
    stat.calls += 1
    t0 = time.perf_counter()

    try:
        tool = TOOL_MAP[func_name]
        if inspect.iscoroutinefunction(tool.func):
            result = await tool.func(ctx=ctx, **args) if tool.accepts_context else await tool.func(**args)
        else:
            result = tool.func(ctx=ctx, **args) if tool.accepts_context else tool.func(**args)

        # On s'assure que output est toujours une str
        if result.success:
            raw = result.data
            output = str(raw) if raw is not None else "(pas de données)"
        else:
            output = f"Erreur outil: {result.error}"
    except Exception as e:
        stat.errors += 1
        output = f"Erreur technique [{func_name}]: {type(e).__name__}: {e}"
        logger.error("Outil %s: %s", func_name, e, exc_info=True)

    elapsed_ms = (time.perf_counter() - t0) * 1000
    stat.total_ms += elapsed_ms
    # Pour le log, on prend les 80 premiers caractères
    try:
        preview = output[:80]
    except Exception:
        preview = str(output)[:80]
    logger.info("Outil %s: %.1fms → %s", func_name, elapsed_ms, preview)
    return output

# ── 10. Boucle de traitement principale ───────────────────────────────
console = Console()

async def process_message(
    user_input: str,
    confirm_callback: Optional[Callable] = None,
    log_callback: Optional[Callable] = None,
    stream_callback: Optional[Callable] = None,
    model: str = MODEL_NAME,
) -> str:
    """
    Traite un message utilisateur.
    - confirm_callback(func_name, args) -> bool : confirmation outil dangereux
    - log_callback(msg: str) : message de statut intermédiaire
    - stream_callback(token: str) : token en temps réel (streaming final)
    """
    global conversation_history

    # Vérifier le cache
    cache_key = f"{model}:{user_input}"
    cached = response_cache.get(cache_key)
    if cached:
        if log_callback:
            await log_callback("⚡ Réponse depuis le cache")
        return cached

    # Initialiser le système prompt si besoin
    if not conversation_history or conversation_history[0].get("role") != "system":
        conversation_history.insert(0, {"role": "system", "content": SYSTEM_PROMPT})

    conversation_history.append({"role": "user", "content": user_input})

    # Contexte glissant : garder system + les N derniers messages
    system_msg = [m for m in conversation_history if m["role"] == "system"]
    recent = [m for m in conversation_history if m["role"] != "system"][-MAX_CONTEXT_LENGTH:]
    messages = system_msg + recent

    for iteration in range(MAX_TOOL_CALLS):
        if log_callback:
            await log_callback(f"🤔 Réflexion (itération {iteration + 1})…")

        t0 = time.perf_counter()
        try:
            response = await ollama_chat(messages, model=model)
        except RuntimeError as e:
            return f"❌ Erreur de connexion: {e}"

        latency_ms = (time.perf_counter() - t0) * 1000
        logger.info("LLM latence: %.0fms", latency_ms)

        assistant_message = response.get("message", {})
        messages.append(assistant_message)

        tool_calls = assistant_message.get("tool_calls", [])

        if tool_calls:
            for tc in tool_calls:
                func_name = tc["function"]["name"]
                args = tc["function"].get("arguments", {})

                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}

                # Convertir les commandes shell en liste
                if func_name == "run_shell" and isinstance(args.get("cmd"), str):
                    args["cmd"] = shlex.split(args["cmd"])

                if log_callback:
                    await log_callback(f"⚙️ {func_name}({', '.join(f'{k}={str(v)[:30]}' for k, v in args.items())})")

                # Demande de confirmation pour outils dangereux
                if func_name in DANGEROUS_TOOLS and confirm_callback is not None:
                    allowed = await confirm_callback(func_name, args)
                    if not allowed:
                        output = "❌ Action refusée par l'utilisateur."
                        if log_callback:
                            await log_callback(output)
                        messages.append({"role": "tool", "content": output, "name": func_name})
                        continue

                output = await execute_tool(func_name, args)

                if log_callback:
                    preview = output[:100] + "…" if len(output) > 100 else output
                    await log_callback(f"✅ {func_name} → {preview}")

                messages.append({"role": "tool", "content": output, "name": func_name})
        else:
            # Réponse finale
            final_answer = assistant_message.get("content", "")
            if not final_answer:
                final_answer = "Je ne suis pas en mesure de répondre à cette demande."

            # Streaming de la réponse finale si callback fourni
            if stream_callback:
                for char in final_answer:
                    await stream_callback(char)
                    await asyncio.sleep(0.005)

            save_to_memory(user_input, final_answer)
            conversation_history.append({"role": "assistant", "content": final_answer})

            # Mettre en cache les réponses simples (sans appel d'outil)
            if iteration == 0:
                response_cache.set(cache_key, final_answer)

            if log_callback:
                await log_callback("✅ Réponse prête")

            return final_answer

    return "⚠️ Limite d'appels d'outils atteinte. La tâche est peut-être trop complexe."

# ── 11. Interface console améliorée ────────────────────────────────────
async def main():
    console.print("[bold green]╔══════════════════════════════╗")
    console.print("[bold green]║   J A R V I S  v2.0          ║")
    console.print("[bold green]╚══════════════════════════════╝")
    console.print(f"[dim]Modèle: {MODEL_NAME} | Workspace: {workspace}[/]")
    console.print("[dim]Commandes: 'quit', 'stats', 'clear', 'model <nom>'[/]\n")
    workspace.mkdir(parents=True, exist_ok=True)

    browser = PlaywrightBrowserAdapter()
    await browser.start()         
    ctx.extras["browser"] = browser

    ctx.extras["desktop"] = PyAutoGUIDesktopAdapter()

    current_model = MODEL_NAME

    while True:
        try:
            user_input = console.input("[bold cyan]you > ")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]Au revoir ![/]")
            break

        user_input = user_input.strip()
        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            break
        elif user_input.lower() == "stats":
            console.print("\n[bold]📊 Statistiques outils:[/]")
            for name, stat in sorted(tool_stats.items()):
                console.print(f"  {name}: {stat.calls} appels, {stat.avg_ms}ms moy, {stat.errors} erreurs")
            console.print(f"\n[bold]🧠 Cache:[/] {response_cache.stats}")
            console.print(f"[bold]💬 Historique:[/] {len(conversation_history)} messages\n")
            continue
        elif user_input.lower() == "clear":
            conversation_history.clear()
            console.print("[green]Historique effacé.[/]")
            continue
        elif user_input.lower().startswith("model "):
            new_model = user_input[6:].strip()
            if new_model in MODELS:
                current_model = MODELS[new_model]
                console.print(f"[green]Modèle: {current_model}[/]")
            else:
                console.print(f"[yellow]Modèles disponibles: {list(MODELS.keys())}[/]")
            continue

        try:
            t_start = time.perf_counter()
            buffer = []

            async def stream_cb(token: str):
                buffer.append(token)
                print(token, end="", flush=True)

            async def log_cb(msg: str):
                console.print(f"[dim italic]{msg}[/]")

            print("[bold green]jarvis > [/]", end="")
            answer = await process_message(
                user_input,
                log_callback=log_cb,
                stream_callback=stream_cb,
                model=current_model,
            )

            if not buffer:
                console.print(f"[bold green]jarvis > [/]", end="")
                console.print(Markdown(answer))

            elapsed = time.perf_counter() - t_start
            console.print(f"\n[dim]⏱ {elapsed:.1f}s[/]\n")

        except Exception as e:
            console.print(f"\n[bold red]Erreur: {e}[/]")
            logger.exception("Erreur process_message")

if __name__ == "__main__":
    asyncio.run(main())