"""Bootstrap : construit toute la pile Jarvis à partir des fichiers de config.

Une fonction unique ``build_app_state(settings_path, ...)`` qui produit un
``AppState`` (dataclass) contenant tout ce dont la gateway a besoin :
- settings
- permissions policy
- audit logger
- sandbox
- registry de tools (avec tools de base enregistrés)
- LLM client + router
- memory store
- session manager
- adapters optionnels (browser, desktop, vision) selon config
- compiled graph

L'``AppState`` est attaché à ``app.state`` au startup et libéré au shutdown.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jarvis.adapters.llm.ollama_client import OllamaClient
from jarvis.adapters.vision.ocr import NoOpOCRAdapter, OCRAdapter
from jarvis.capabilities.memory.working import WorkingMemory
from jarvis.capabilities.perception.screen_observer import ScreenObserver
from jarvis.capabilities.tools.conversation import all_conversation_tools
from jarvis.capabilities.tools.filesystem import all_filesystem_tools
from jarvis.capabilities.tools.net import all_net_tools
from jarvis.capabilities.tools.python_exec import all_python_tools
from jarvis.capabilities.tools.memory import all_memory_tools
from jarvis.capabilities.tools.registry import ToolRegistry
from jarvis.capabilities.tools.shell import all_shell_tools
from jarvis.cognition.router import ModelRouter, RoutingPolicy
from jarvis.gateway.session_manager import SessionManager
from jarvis.platform.audit import AuditLogger
from jarvis.platform.auth import TokenStore
from jarvis.platform.config import Settings
from jarvis.platform.permissions import PermissionChecker, PermissionPolicy
from jarvis.platform.sandbox import Sandbox

logger = logging.getLogger(__name__)


@dataclass
class AppState:
    """Tous les singletons partagés par la gateway."""

    settings: Settings
    policy: PermissionPolicy
    checker: PermissionChecker
    audit: AuditLogger
    sandbox: Sandbox
    memory: Any  # MemoryStore (WorkingMemory ou CompositeMemory)
    registry: ToolRegistry
    llm_client: Any  # LLMClient (Ollama au MVP)
    router: ModelRouter
    sessions: SessionManager
    token_store: TokenStore
    build_graph_for: Any  # callable: Session → CompiledGraph
    # Multi-agents (étape 12) — rétro-compatible : si on n'utilise pas
    # build_meta_graph_for, le comportement reste identique.
    agent_registry: Any = None  # AgentRegistry | None
    build_meta_graph_for: Any = None  # callable: Session → MetaGraph

    # Adapters optionnels (None si non activés en config)
    browser: Any = None
    desktop: Any = None
    ocr: OCRAdapter = field(default_factory=NoOpOCRAdapter)
    screen_observer: ScreenObserver | None = None
    stt: Any = None  # STTAdapter | None
    tts: Any = None  # TTSAdapter | None

    async def aclose(self) -> None:
        """Libère les ressources. Idempotent."""
        # Browser : stop proprement si démarré
        if self.browser is not None:
            try:
                await self.browser.stop()
            except Exception:  # noqa: BLE001
                logger.exception("browser stop failed")
        try:
            self.audit.close()
        except Exception:  # noqa: BLE001
            logger.exception("audit close failed")
        try:
            await self.llm_client.aclose()
        except Exception:  # noqa: BLE001
            logger.exception("llm client close failed")


def _build_browser(cfg) -> Any:
    """Instancie l'adapter navigateur selon la config.

    Si l'adapter est activé mais sa dépendance pip manque, on émet un
    warning et on retourne None. L'agent continue à fonctionner sans
    browser plutôt que de planter au démarrage.
    """
    if not cfg.enabled:
        return None
    if cfg.type == "playwright":
        try:
            from jarvis.adapters.browser.playwright_adapter import (
                PlaywrightBrowserAdapter,
            )
        except ImportError as e:
            logger.warning(
                "Browser activé mais Playwright non installé (%s). "
                "Exécuter : pip install playwright && playwright install chromium",
                e,
            )
            return None
        return PlaywrightBrowserAdapter(
            headless=cfg.headless,
            user_agent=cfg.user_agent,
        )
    raise ValueError(f"Type d'adapter browser inconnu : {cfg.type}")


def _build_desktop(cfg) -> Any:
    """Instancie l'adapter desktop selon la config."""
    if not cfg.enabled:
        return None
    if cfg.type == "pyautogui":
        try:
            from jarvis.adapters.desktop.pyautogui_adapter import (
                PyAutoGUIDesktopAdapter,
            )
        except ImportError as e:
            logger.warning(
                "Desktop activé mais pyautogui non installé (%s). "
                "Exécuter : pip install pyautogui pillow",
                e,
            )
            return None
        return PyAutoGUIDesktopAdapter(failsafe=cfg.failsafe)
    raise ValueError(f"Type d'adapter desktop inconnu : {cfg.type}")


def _build_ocr(cfg) -> OCRAdapter:
    """Instancie l'adapter OCR selon la config."""
    if cfg.ocr == "noop":
        return NoOpOCRAdapter()
    # Place pour PaddleOCRAdapter plus tard
    raise ValueError(f"Type d'adapter OCR inconnu : {cfg.ocr}")


def _build_stt(cfg) -> Any:
    """Instancie l'adapter STT (Whisper). None si désactivé ou import KO."""
    if not cfg.enabled:
        return None
    if cfg.type == "noop":
        from jarvis.adapters.stt import NoOpSTTAdapter
        return NoOpSTTAdapter()
    if cfg.type == "whisper":
        try:
            from jarvis.adapters.stt import WhisperSTTAdapter
            import faster_whisper  # noqa: F401 — vérif import dispo
        except ImportError as e:
            logger.warning(
                "STT Whisper activé mais faster-whisper non installé (%s). "
                "Exécuter : pip install faster-whisper",
                e,
            )
            return None
        return WhisperSTTAdapter(
            model_size=cfg.model_size,
            device=cfg.device,
            compute_type=cfg.compute_type,
            language=cfg.language,
        )
    raise ValueError(f"Type d'adapter STT inconnu : {cfg.type}")


def _build_tts(cfg) -> Any:
    """Instancie l'adapter TTS (edge-tts). None si désactivé ou import KO."""
    if not cfg.enabled:
        return None
    if cfg.type == "noop":
        from jarvis.adapters.tts import NoOpTTSAdapter
        return NoOpTTSAdapter()
    if cfg.type == "edge":
        try:
            from jarvis.adapters.tts import EdgeTTSAdapter
            import edge_tts  # noqa: F401
        except ImportError as e:
            logger.warning(
                "TTS edge activé mais edge-tts non installé (%s). "
                "Exécuter : pip install edge-tts",
                e,
            )
            return None
        return EdgeTTSAdapter(
            default_voice=cfg.voice,
            rate=cfg.rate,
            pitch=cfg.pitch,
        )
    raise ValueError(f"Type d'adapter TTS inconnu : {cfg.type}")


def build_app_state(
    config_path: str | Path = "config/default.yaml",
    permissions_path: str | Path = "config/permissions.yaml",
    models_path: str | Path = "config/models.yaml",
) -> AppState:
    """Construit l'``AppState`` complet à partir des fichiers de config."""
    # 1. Settings
    settings = Settings.load(config_path)
    settings.ensure_directories()

    # 2. Permissions
    policy = PermissionPolicy.load(permissions_path)
    checker = PermissionChecker(policy)

    # 3. Audit
    audit_path = settings.audit.resolved_path(settings.system.data_dir)
    audit = AuditLogger(
        audit_path,
        rotation_size_mb=settings.audit.rotation_size_mb,
        enabled=settings.audit.enabled,
    )

    # 4. Sandbox
    sandbox = Sandbox(
        workspace=settings.system.workspace,
        default_timeout_s=settings.sandbox.shell_timeout_s,
        max_memory_mb=settings.sandbox.max_memory_mb,
    )

    # 5. Memory
    # 5. Memory — RAM seule ou composite (RAM + SQLite persistant)
    memory: Any
    working = WorkingMemory(max_size=settings.memory.working_size)
    if settings.memory.persistent:
        from jarvis.capabilities.memory.composite import CompositeMemory
        from jarvis.capabilities.memory.episodic import EpisodicMemory

        sqlite_path = Path(settings.memory.sqlite_path)
        if not sqlite_path.is_absolute():
            sqlite_path = Path(settings.system.data_dir) / sqlite_path
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        episodic = EpisodicMemory(str(sqlite_path))
        memory = CompositeMemory(fast=working, persistent=episodic)
        logger.info("Mémoire persistante activée : %s", sqlite_path)
    else:
        memory = working

    # 6. Adapters optionnels
    browser = _build_browser(settings.adapters.browser)
    desktop = _build_desktop(settings.adapters.desktop)
    ocr = _build_ocr(settings.adapters.vision)
    stt = _build_stt(settings.adapters.stt)
    tts = _build_tts(settings.adapters.tts)
    screen_observer = (
        ScreenObserver(desktop=desktop, ocr=ocr) if desktop is not None else None
    )

    # 7. Tool registry — registre tous les tools applicables
    registry = ToolRegistry(
        checker=checker,
        audit=audit,
        sandbox=sandbox,
        settings=settings,
    )
    registry.register_many(all_conversation_tools())  # ``answer`` en premier
    registry.register_many(all_filesystem_tools())
    registry.register_many(all_shell_tools())
    registry.register_many(all_memory_tools())
    registry.register_many(all_net_tools())
    registry.register_many(all_python_tools())

    if browser is not None:
        from jarvis.capabilities.tools.browser import all_browser_tools
        registry.register_many(all_browser_tools())

    if desktop is not None:
        from jarvis.capabilities.tools.desktop import all_desktop_tools
        registry.register_many(all_desktop_tools())

    # 8. LLM
    llm_client = OllamaClient()

    # 9. Router
    routing = RoutingPolicy.load(models_path)
    router = ModelRouter(llm_client, routing)

    # 10. Sessions
    sessions = SessionManager(
        policy,
        resume_ttl_s=float(policy.default_session.max_elevation_duration_s),
    )

    # 11. Token store + bootstrap admin token éventuel
    tokens_path = Path(settings.auth.tokens_path)
    if not tokens_path.is_absolute():
        tokens_path = Path(settings.system.data_dir) / tokens_path
    token_store = TokenStore(tokens_path)

    if token_store.is_empty() and settings.auth.bootstrap_admin_token:
        issued = token_store.create(label="bootstrap-admin", is_admin=True)
        # On affiche en log WARNING pour être très visible.
        # Le secret n'est exposé qu'une fois ; l'admin doit le copier.
        logger.warning(
            "═" * 70 + "\n"
            "  PREMIER DÉMARRAGE — TOKEN ADMIN GÉNÉRÉ\n"
            "  token_id = %s\n"
            "  secret   = %s\n"
            "  Copier maintenant — il ne sera plus jamais affiché.\n"
            "  Utiliser dans : Authorization: Bearer %s\n"
            + "═" * 70,
            issued.token_id, issued.secret, issued.secret,
        )

    # 11. Factory de graphe — injecte les adapters dans Deps
    from jarvis.orchestrator.agents import (
        AgentRegistry,
        BrowserAgent,
        DefaultAgent,
    )
    from jarvis.orchestrator.deps import Deps
    from jarvis.orchestrator.graph import build_graph
    from jarvis.orchestrator.meta_graph import build_meta_graph

    def build_graph_for(
        session: Any,
        request_context: Any = None,
        event_bus: Any = None,
    ) -> Any:
        deps = Deps(
            registry=registry,
            router=router,
            memory=memory,
            session=session,
            settings=settings,
            browser=browser,
            desktop=desktop,
            screen_observer=screen_observer,
            request_context=request_context,
            event_bus=event_bus,
        )
        return build_graph(deps)

    # Registry d'agents (étape 12) — toujours default. BrowserAgent ajouté
    # ssi l'adapter browser est activé (sinon registry sub-agent vide).
    agent_registry = AgentRegistry()
    agent_registry.register(DefaultAgent())
    if browser is not None:
        agent_registry.register(BrowserAgent())

    def build_meta_graph_for(
        session: Any,
        request_context: Any = None,
        event_bus: Any = None,
    ) -> Any:
        deps = Deps(
            registry=registry,
            router=router,
            memory=memory,
            session=session,
            settings=settings,
            browser=browser,
            desktop=desktop,
            screen_observer=screen_observer,
            request_context=request_context,
            event_bus=event_bus,
        )
        return build_meta_graph(deps, agent_registry)

    logger.info(
        "AppState construit : %d tools, browser=%s, desktop=%s, workspace=%s",
        len(registry.list_tools()),
        browser is not None,
        desktop is not None,
        settings.system.workspace,
    )

    return AppState(
        settings=settings,
        policy=policy,
        checker=checker,
        audit=audit,
        sandbox=sandbox,
        memory=memory,
        registry=registry,
        llm_client=llm_client,
        router=router,
        sessions=sessions,
        token_store=token_store,
        build_graph_for=build_graph_for,
        agent_registry=agent_registry,
        build_meta_graph_for=build_meta_graph_for,
        browser=browser,
        desktop=desktop,
        ocr=ocr,
        screen_observer=screen_observer,
        stt=stt,
        tts=tts,
    )
