"""Helpers pour construire un sous-``ToolRegistry`` à partir d'un parent.

Un sub-agent doit voir un sous-ensemble des tools du registry parent. Pour
ça, on crée un nouveau ``ToolRegistry`` en partageant les mêmes
dépendances (checker, audit, sandbox, settings) mais avec une liste de
tools filtrée.

Convention : on filtre par PREFIX de nom (ex : "browser_*" → tous les tools
qui commencent par "browser_"). C'est simple, explicite, sans magie.
"""

from __future__ import annotations

from collections.abc import Iterable

from jarvis.capabilities.tools.base import Tool
from jarvis.capabilities.tools.registry import ToolRegistry


def filter_registry_by_names(
    parent: ToolRegistry, names: Iterable[str]
) -> ToolRegistry:
    """Crée un nouveau ``ToolRegistry`` contenant uniquement les tools
    listés. Partage les mêmes deps (checker, audit, sandbox, settings).

    Si un nom ne correspond à aucun tool parent, il est silencieusement
    ignoré — c'est cohérent avec l'idée d'agents qui *peuvent* utiliser
    certains tools mais ne plantent pas si l'admin a désactivé l'un d'eux.
    """
    wanted = set(names)
    sub = ToolRegistry(
        checker=parent.checker,
        audit=parent.audit,
        sandbox=parent.sandbox,
        settings=parent.settings,
    )
    for tool in parent.list_tools():
        if tool.name in wanted:
            sub.register(tool)
    return sub


def filter_registry_by_prefix(
    parent: ToolRegistry, prefixes: Iterable[str]
) -> ToolRegistry:
    """Variante : filtre par préfixe de nom (ex: 'browser_')."""
    prefix_tuple = tuple(prefixes)
    sub = ToolRegistry(
        checker=parent.checker,
        audit=parent.audit,
        sandbox=parent.sandbox,
        settings=parent.settings,
    )
    for tool in parent.list_tools():
        if tool.name.startswith(prefix_tuple):
            sub.register(tool)
    return sub
