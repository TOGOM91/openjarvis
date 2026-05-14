"""Templates des prompts du planner et du critic.

Les prompts sont *isolés ici* pour pouvoir les itérer sans toucher au code.
Conventions :
- System prompt court et précis : qui le modèle est, ce qu'on attend.
- User prompt structuré avec sections délimitées par marqueurs Markdown.
- Sortie JSON forcée via ``response_format="json"`` côté GenerationOptions.

Si tu trouves que le planner manque parfois sa cible, c'est ici qu'on agit
en premier — pas dans le code des nœuds. Une amélioration de prompt vaut
souvent mieux qu'un patch architectural.
"""

from __future__ import annotations

import json
from typing import Any


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


PLANNER_SYSTEM = """\
Tu es un planificateur. Réponds UNIQUEMENT en JSON. Pas de texte autour. Pas de <think>. Pas de ```. Commence par { et finis par }.

Format STRICT :
{"reasoning": "courte explication", "steps": [{"tool": "nom_tool", "arguments": {}, "rationale": "pourquoi"}]}

Règles :
1. Utilise EXACTEMENT un tool de la liste fournie par étape.
2. Si l'utilisateur dit bonjour, pose une question ou veut une explication courte, utilise UNIQUEMENT le tool "answer" avec un argument "text".
3. NE retourne JAMAIS steps vide. Si rien à faire, fais quand même un answer.
4. N'invente PAS de tool qui n'est pas dans la liste.

Exemple 1 — salutation :
Intent: "Bonjour"
Réponse: {"reasoning":"salutation","steps":[{"tool":"answer","arguments":{"text":"Bonjour ! Comment puis-je vous aider ?"},"rationale":"répondre"}]}

Exemple 2 — lire fichier :
Intent: "Lis README.md"
Réponse: {"reasoning":"lire puis répondre","steps":[{"tool":"read_file","arguments":{"path":"README.md"},"rationale":"lecture"},{"tool":"answer","arguments":{"text":"Le contenu du fichier sera ici"},"rationale":"présentation"}]}
"""


def build_planner_user_prompt(
    intent: str,
    available_tools: list[dict[str, Any]],
    memory_context: list[dict[str, Any]] | None = None,
    previous_attempt: dict[str, Any] | None = None,
) -> str:
    """Construit le user prompt du planner.

    Args:
        intent: intention en langage naturel.
        available_tools: liste des tools exposables (issue de
            ``registry.llm_definitions(session)``).
        memory_context: extraits de mémoire pertinents (RAG perceive).
        previous_attempt: résumé d'une tentative précédente échouée
            (pour le replan : on inclut le verdict du critic).
    """
    parts = ["## Intention\n", intent, "\n\n"]

    parts.append("## Tools disponibles\n")
    if not available_tools:
        parts.append("(aucun tool disponible — retourner un plan vide)\n")
    else:
        parts.append("```json\n")
        parts.append(json.dumps(available_tools, ensure_ascii=False, indent=2))
        parts.append("\n```\n")

    if memory_context:
        parts.append("\n## Contexte mémoire\n")
        parts.append(
            "Éléments potentiellement pertinents extraits de la mémoire :\n"
        )
        for item in memory_context[:5]:
            preview = (item.get("content") or "")[:200]
            parts.append(f"- {preview}\n")

    if previous_attempt:
        parts.append("\n## Tentative précédente — feedback\n")
        parts.append(
            "Une tentative a déjà été faite. Voici le verdict du critic :\n"
        )
        parts.append(f"- Score : {previous_attempt.get('score', '?')}\n")
        parts.append(f"- Raison : {previous_attempt.get('rationale', '?')}\n")
        next_hint = previous_attempt.get("suggested_next")
        if next_hint:
            parts.append(f"- Suggestion : {next_hint}\n")
        parts.append(
            "\nProduis un plan amélioré qui adresse explicitement ce feedback.\n"
        )

    parts.append(
        "\n## Sortie attendue\n"
        "Produis le JSON conforme au format imposé par le system prompt. "
        "Aucun texte hors JSON.\n"
    )
    return "".join(parts)


# ---------------------------------------------------------------------------
# Critic
# ---------------------------------------------------------------------------


CRITIC_SYSTEM = """\
Tu es le critic d'un assistant personnel. Ton rôle : évaluer SI l'exécution
d'un plan a satisfait l'intention utilisateur.

Tu es STRICT : tu n'accordes ``is_satisfactory: true`` que si l'intention
est réellement remplie ou que la réponse contient l'information demandée.
Un plan qui a juste "tenté" sans résultat exploitable n'est pas satisfaisant.

Règles strictes :
1. Tu réponds UNIQUEMENT en JSON valide, sans texte autour.
2. Tu juges sur les FAITS (résultats des actions), pas sur les intentions.
3. Si non satisfaisant, tu donnes une suggestion CONCRÈTE pour le replan,
   ou tu indiques que l'objectif est inatteignable.

Format de sortie :
{
  "is_satisfactory": true | false,
  "score": <float 0.0 à 1.0>,
  "rationale": "Justification factuelle en 1-3 phrases.",
  "suggested_next": "Suggestion pour le replan, ou null si satisfaisant."
}
"""


def build_critic_user_prompt(
    intent: str,
    plan_summary: str,
    action_results: list[dict[str, Any]],
) -> str:
    """Construit le user prompt du critic."""
    parts = ["## Intention utilisateur\n", intent, "\n\n"]
    parts.append("## Plan exécuté\n")
    parts.append(plan_summary or "(aucun plan)")
    parts.append("\n\n## Résultats des actions\n")
    if not action_results:
        parts.append("(aucune action exécutée)\n")
    else:
        for i, r in enumerate(action_results):
            status = "✓" if r.get("success") else "✗"
            parts.append(
                f"{i+1}. {status} {r.get('tool')} → "
                f"{r.get('summary') or r.get('error', '')}\n"
            )
    parts.append(
        "\n## Sortie attendue\n"
        "JSON conforme au format imposé. Aucun texte hors JSON.\n"
    )
    return "".join(parts)


# ---------------------------------------------------------------------------
# Final answer
# ---------------------------------------------------------------------------


FINAL_ANSWER_SYSTEM = """\
Tu es un assistant personnel local. À partir de l'intention de l'utilisateur
et des résultats des actions exécutées, produis une réponse finale claire,
concise, et en français.

Règles :
- Réponds en texte libre (pas de JSON).
- Cite les chiffres et noms exacts trouvés dans les résultats.
- N'invente rien : si une info n'est pas dans les résultats, dis-le.
- Sois bref : 2 à 6 phrases maximum sauf si une liste détaillée est demandée.
"""


def build_final_answer_user_prompt(
    intent: str,
    action_results: list[dict[str, Any]],
) -> str:
    parts = ["## Intention\n", intent, "\n\n## Résultats\n"]
    for i, r in enumerate(action_results):
        status = "✓" if r.get("success") else "✗"
        parts.append(
            f"{i+1}. {status} {r.get('tool')} → "
            f"{r.get('summary') or r.get('error', '')}\n"
        )
    parts.append("\nProduis ta réponse finale maintenant.\n")
    return "".join(parts)