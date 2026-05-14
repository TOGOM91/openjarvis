"""Sub-agents spécialisés.

Architecture : un graphe parent dispatcher orchestre un seul appel à
un sub-agent (ou au fallback ``default``). Chaque sub-agent est un
``CompiledGraph`` autonome avec son propre registry de tools filtré.
"""

from jarvis.orchestrator.agents.base import AgentSpec, SubAgent
from jarvis.orchestrator.agents.browser import BrowserAgent
from jarvis.orchestrator.agents.default import DefaultAgent
from jarvis.orchestrator.agents.registry import AgentNotFound, AgentRegistry

__all__ = [
    "SubAgent",
    "AgentSpec",
    "AgentRegistry",
    "AgentNotFound",
    "DefaultAgent",
    "BrowserAgent",
]
