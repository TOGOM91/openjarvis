"""L6 — Gateway HTTP (FastAPI).

API HTTP/JSON exposant l'agent Jarvis. Consommée par le CLI, la future GUI
PySide6, et la future app mobile.
"""

from jarvis.gateway.app import create_app
from jarvis.gateway.bootstrap import AppState, build_app_state

__all__ = ["create_app", "build_app_state", "AppState"]
