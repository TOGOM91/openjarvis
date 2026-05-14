"""App FastAPI principal de Jarvis.

Le bootstrap se fait dans le lifespan :
- au startup : construit ``AppState`` complet et l'attache à ``app.state``.
- au shutdown : libère les ressources (audit, LLM client).

L'app reste mince — toute la logique vit dans les routes et les couches
en dessous. C'est volontaire : la gateway est juste une *interface*, pas
le siège du métier.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from jarvis.gateway.auth_middleware import AuthMiddleware
from jarvis.gateway.bootstrap import AppState, build_app_state
from jarvis.gateway.routes import (
    admin_router,
    chat_router,
    chat_stream_router,
    memory_router,
    tools_router,
)
from jarvis.gateway.routes.auth import router as auth_router
from jarvis.gateway.routes.voice import router as voice_router

logger = logging.getLogger(__name__)


def _make_lifespan(app_state: AppState, own: bool):
    """Construit un lifespan FastAPI qui attache un AppState à app.state.

    Args:
        app_state: l'état partagé.
        own: si True, on appelle ``aclose()`` au shutdown (mode "on a
            construit le state nous-mêmes"). Si False (état injecté par
            un test), on ne le ferme pas.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.app_state = app_state
        logger.info("Jarvis gateway démarrée")
        try:
            yield
        finally:
            if own:
                await app_state.aclose()
            logger.info("Jarvis gateway arrêtée")

    return lifespan


def create_app(
    config_path: str | Path = "config/default.yaml",
    permissions_path: str | Path = "config/permissions.yaml",
    models_path: str | Path = "config/models.yaml",
    app_state: AppState | None = None,
) -> FastAPI:
    """Factory de l'app FastAPI.

    Pour la prod : ``app = create_app()`` puis ``uvicorn app:app``.
    Pour les tests : ``app = create_app(app_state=mock_state)``.
    """
    # On construit l'état AVANT FastAPI pour pouvoir lui passer au middleware.
    # Le lifespan le réutilisera tel quel.
    if app_state is None:
        app_state = build_app_state(
            config_path=config_path,
            permissions_path=permissions_path,
            models_path=models_path,
        )
        owned_state = True
    else:
        owned_state = False

    app = FastAPI(
        title="Jarvis Gateway",
        description="Personal AI Operating System — local-first agent",
        version="0.1.0",
        lifespan=_make_lifespan(app_state=app_state, own=owned_state),
    )

    # Middleware d'auth (avant les routes)
    app.add_middleware(
        AuthMiddleware,
        token_store=app_state.token_store,
        auth_required=app_state.settings.auth.require_local_auth,
    )

    app.include_router(chat_router)
    app.include_router(chat_stream_router)
    app.include_router(tools_router)
    app.include_router(memory_router)
    app.include_router(admin_router)
    app.include_router(auth_router)
    app.include_router(voice_router)

    # PWA mobile — servie sur /app (index.html) + /app/manifest.json
    _static = Path(__file__).parent / "static"
    if _static.exists():
        app.mount("/app/static", StaticFiles(directory=str(_static)), name="static")

        @app.get("/app", include_in_schema=False)
        async def serve_pwa():
            return FileResponse(str(_static / "index.html"))

        @app.get("/app/manifest.json", include_in_schema=False)
        async def serve_manifest():
            return FileResponse(str(_static / "manifest.json"), media_type="application/manifest+json")

    return app


# Instance par défaut pour `uvicorn jarvis.gateway.app:app`
# (utilise les chemins par défaut config/*.yaml relatifs au cwd).
def get_default_app() -> FastAPI:
    return create_app()
