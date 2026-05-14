"""Routes FastAPI de la gateway."""

from jarvis.gateway.routes.admin import router as admin_router
from jarvis.gateway.routes.chat import router as chat_router
from jarvis.gateway.routes.chat_stream import router as chat_stream_router
from jarvis.gateway.routes.memory import router as memory_router
from jarvis.gateway.routes.tools import router as tools_router

__all__ = [
    "chat_router",
    "chat_stream_router",
    "tools_router",
    "memory_router",
    "admin_router",
]
