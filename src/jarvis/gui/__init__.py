"""L7 — GUI PySide6.

Cliente la gateway HTTP. La GUI ne contient PAS de logique métier — c'est
juste une vue qui consomme l'API.
"""

from jarvis.gui.client import ChatResult, JarvisClient, JarvisClientError

__all__ = ["JarvisClient", "ChatResult", "JarvisClientError"]
