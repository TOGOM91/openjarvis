"""Container d'injection pour les nœuds.

Chaque nœud du graphe reçoit ce ``Deps`` qui groupe les ressources externes
dont il a besoin. C'est plus propre que d'injecter chaque ressource une par
une à chaque appel, et ça simplifie l'évolution (on ajoute un champ ici
sans toucher aux signatures des nœuds).

Conventions :
- ``Deps`` est immutable après création (pas mutable runtime).
- Chaque nœud lit uniquement les champs dont il a besoin. Un nœud qui n'a
  pas besoin du memory_store ne le touche pas.
- Les éléments optionnels peuvent être ``None`` — les nœuds qui en ont
  besoin doivent gérer le cas (typiquement avec un patch ``errors``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Deps:
    """Container des ressources externes injectées aux nœuds.

    Champs :
        registry: ToolRegistry pour le dispatch des tools.
        router: ModelRouter pour les appels LLM (planner, critic, final).
        memory: MemoryStore (optionnel — permet aux nœuds perceive/remember
            de fonctionner).
        session: Session de permissions de l'utilisateur courant.
        settings: Settings runtime du système.
        browser: BrowserAdapter (optionnel) — injecté dans ctx.extras["browser"].
        desktop: DesktopAdapter (optionnel) — injecté dans ctx.extras["desktop"].
        screen_observer: ScreenObserver (optionnel) — pour le nœud perceive.
    """

    registry: Any  # ToolRegistry
    router: Any  # ModelRouter
    memory: Any = None  # MemoryStore | None
    session: Any = None  # Session | None
    settings: Any = None  # Settings | None
    browser: Any = None  # BrowserAdapter | None
    desktop: Any = None  # DesktopAdapter | None
    screen_observer: Any = None  # ScreenObserver | None
    event_bus: Any = None  # EventBus | None — si None, pas d'émission
    # Contexte de la requête (local/remote) pour le filtrage scopes.
    # Défaut LOCAL pour rester rétro-compatible avec les invocations directes
    # (CLI embedded, scripts Python).
    request_context: Any = None  # RequestContext | None (LOCAL si None)
