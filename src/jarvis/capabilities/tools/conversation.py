"""Tools conversationnels.

Le tool ``answer`` permet au planner de produire une réponse textuelle
directe sans passer par un outil système. C'est ce qui rend l'agent
capable de gérer des intentions purement conversationnelles
("bonjour", "qui es-tu", "explique-moi X") au lieu de chercher
désespérément à filer une action filesystem ou shell.

Convention : le contenu retourné est ré-injecté tel quel par le
``finalize_node`` dans ``final_answer`` quand il s'agit de l'unique
action exécutée.
"""

from __future__ import annotations

from jarvis.capabilities.tools.base import Tool, ToolResult, tool


@tool()
def answer(text: str) -> ToolResult:
    """Répond directement à l'utilisateur en texte naturel.

    À utiliser quand l'intention ne demande aucune action système
    (question conversationnelle, salutation, demande d'explication
    par cœur, etc.) ou quand toutes les actions sont déjà faites et
    qu'il reste à formuler la conclusion.

    Args:
        text: la réponse en français adressée à l'utilisateur.
    """
    return ToolResult.ok(data=text, kind="answer")


def all_conversation_tools() -> list[Tool]:
    return [answer]
