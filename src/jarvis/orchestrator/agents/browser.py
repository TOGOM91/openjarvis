"""Sub-agent navigateur : spécialisé pour les tâches web.

Contraintes structurelles :
- Voit uniquement les tools ``browser_*`` du registry parent.
- Si ces tools ne sont pas enregistrés (adapter browser désactivé), le
  sub-agent fonctionne mais avec un registry vide — le planner produira
  alors un plan vide et le critic conclura proprement.
- Hérite de toutes les autres ressources du parent (memory, router, audit…).

Usage typique :
- "Va sur le site X et trouve Y"
- "Compare les prix de Z sur deux marchands"
- "Résume les 3 derniers articles de tel blog"
"""

from __future__ import annotations

from typing import Any

from dataclasses import replace

from jarvis.orchestrator.agents._tools import filter_registry_by_prefix
from jarvis.orchestrator.agents.base import AgentSpec, SubAgent
from jarvis.orchestrator.deps import Deps
from jarvis.orchestrator.graph import build_graph


class BrowserAgent(SubAgent):
    """Agent spécialisé pour la navigation web."""

    @property
    def spec(self) -> AgentSpec:
        return AgentSpec(
            name="browser",
            description=(
                "Agent de navigation web. À utiliser quand l'utilisateur "
                "demande d'aller sur un site, de chercher quelque chose sur "
                "le web, de remplir un formulaire en ligne, ou d'extraire "
                "des informations d'une page web."
            ),
            keywords=[
                "web", "site", "page", "url", "http", "navigateur",
                "browser", "googler", "rechercher en ligne",
            ],
            typical_scopes=["browser.read", "browser.write"],
        )

    def build_graph(self, parent_deps: Deps) -> Any:
        # Filtrage du registry : on ne garde que les tools browser_*
        sub_registry = filter_registry_by_prefix(
            parent_deps.registry, prefixes=["browser_"]
        )
        # Deps "fork" : registry filtré, tout le reste partagé.
        sub_deps = replace(parent_deps, registry=sub_registry)
        return build_graph(sub_deps)
