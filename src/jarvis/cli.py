"""CLI Jarvis.

Usage :
    jarvis "ton intention en langage naturel"

Le CLI peut fonctionner en deux modes :

1. **Mode embedded** (défaut) : construit l'AppState localement et invoque
   le graphe directement, sans serveur HTTP. C'est rapide et autonome.

2. **Mode remote** (``--server URL``) : tape sur une gateway en cours
   d'exécution (utile pour la GUI ou pour debug). HTTP via httpx.

   En mode remote, on peut authentifier avec un token API :
   - ``--token <secret>`` en argument, ou
   - variable d'environnement ``JARVIS_API_TOKEN``.

Gestion de l'interrupt confirmation : si l'agent demande une confirmation,
le CLI affiche les détails et lit la réponse user en interactif, puis
reprend automatiquement.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import httpx


def __respoprintnse(resp: dict[str, Any]) -> None:
    """Affiche une ChatResponse de manière humanisée."""
    status = resp.get("status", "?")
    print(f"\n[status: {status}]")
    actions = resp.get("actions", [])
    if actions:
        print(f"\n{len(actions)} action(s) exécutée(s) :")
        for a in actions:
            mark = "✓" if a.get("success") else "✗"
            tool = a.get("tool", "?")
            summary = a.get("summary") or a.get("error") or ""
            print(f"  {mark} {tool} — {summary[:120]}")
    if resp.get("errors"):
        print("\nErreurs :")
        for e in resp["errors"]:
            print(f"  • {e}")
    answer = resp.get("final_answer")
    if answer:
        print(f"\n→ {answer}")


def _prompt_confirmation(payload: dict[str, Any]) -> str:
    """Demande à l'utilisateur s'il accepte une action dangereuse."""
    print("\n" + "=" * 60)
    print("⚠  CONFIRMATION REQUISE")
    print("=" * 60)
    print(f"Tool      : {payload.get('tool')}")
    print(f"Raison    : {payload.get('reason')}")
    args = payload.get("arguments", {})
    if args:
        print(f"Arguments :")
        for k, v in args.items():
            preview = str(v)
            if len(preview) > 100:
                preview = preview[:97] + "…"
            print(f"  {k} = {preview}")
    scopes = payload.get("required_scopes", [])
    if scopes:
        print(f"Scopes    : {', '.join(scopes)}")
    print("=" * 60)
    while True:
        ans = input("Accepter ? [y/N] : ").strip().lower()
        if ans in ("y", "yes", "o", "oui"):
            return "accepted"
        if ans in ("", "n", "no", "non"):
            return "rejected"


# ---------------------------------------------------------------------------
# Mode embedded — pas de serveur HTTP
# ---------------------------------------------------------------------------


async def run_embedded(
    intent: str,
    config_path: Path,
    session_id: str | None,
    max_iterations: int,
) -> int:
    """Exécute l'agent en local sans serveur."""
    from jarvis.gateway.bootstrap import build_app_state
    from jarvis.orchestrator.state import AgentState

    config_dir = config_path.parent
    app_state = build_app_state(
        config_path=config_path,
        permissions_path=config_dir / "permissions.yaml",
        models_path=config_dir / "models.yaml",
    )
    try:
        session = app_state.sessions.get_or_create(session_id)
        graph = app_state.build_graph_for(session)

        current_state = AgentState(
            intent=intent,
            session_id=session.session_id,
            max_iterations=max_iterations,
        )

        # Boucle confirmation (max 10 itérations de confirmation pour sécurité)
        for _ in range(10):
            final = await graph.ainvoke(current_state)
            pending = final.get("confirmation_pending")
            if pending is None:
                _print_state_final(final)
                return 0

            # On affiche les actions déjà faites avant la pause
            _print_state_partial(final)

            decision = _prompt_confirmation(
                {
                    "tool": pending.tool,
                    "reason": pending.reason,
                    "arguments": pending.arguments,
                    "required_scopes": pending.required_scopes,
                }
            )
            # Préparer le state pour reprise
            current_state = AgentState.model_validate(final)
            current_state.confirmation_decision = decision  # type: ignore[assignment]
            current_state.confirmation_pending = None
            current_state.done = False

        print("\n✗ Trop de demandes de confirmation, abandon.")
        return 2
    finally:
        await app_state.aclose()


def _print_state_partial(final: dict[str, Any]) -> None:
    """Affiche l'état au moment d'une pause confirmation."""
    actions = final.get("action_results", [])
    if actions:
        print(f"\n{len(actions)} action(s) déjà exécutée(s) avant la pause :")
        for a in actions:
            mark = "✓" if a.success else "✗"
            print(f"  {mark} {a.tool} — {a.summary[:120]}")


def _print_state_final(final: dict[str, Any]) -> None:
    """Affiche le state final."""
    actions = final.get("action_results", [])
    iterations = final.get("iteration", 0)
    print(f"\n[iterations: {iterations}, actions: {len(actions)}]")
    if actions:
        for a in actions:
            mark = "✓" if a.success else "✗"
            print(f"  {mark} {a.tool} — {(a.summary or a.error)[:120]}")
    errors = final.get("errors", [])
    if errors:
        print("\nErreurs :")
        for e in errors:
            print(f"  • {e.node}: {e.message}")
    answer = final.get("final_answer")
    if answer:
        print(f"\n→ {answer}")


# ---------------------------------------------------------------------------
# Mode remote — parle à une gateway HTTP
# ---------------------------------------------------------------------------


async def run_remote(
    intent: str,
    server_url: str,
    session_id: str | None,
    max_iterations: int,
    token: str | None = None,
) -> int:
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(
        base_url=server_url, timeout=300.0, headers=headers
    ) as client:
        resp = await client.post(
            "/chat",
            json={
                "intent": intent,
                "session_id": session_id,
                "max_iterations": max_iterations,
            },
        )
        if resp.status_code == 401:
            print(
                "\n✗ 401 Unauthorized : token manquant ou invalide.\n"
                "  Passer --token <secret> ou définir JARVIS_API_TOKEN.",
                file=sys.stderr,
            )
            return 1
        resp.raise_for_status()
        data = resp.json()

        for _ in range(10):
            if data.get("status") != "confirmation_required":
                _print_response(data)
                return 0
            print("\nActions déjà exécutées :")
            for a in data.get("actions", []):
                mark = "✓" if a.get("success") else "✗"
                print(f"  {mark} {a.get('tool')} — {a.get('summary', '')[:120]}")
            decision = _prompt_confirmation(data.get("confirmation", {}))
            tok = data.get("resume_token")
            resp = await client.post(
                "/chat/confirm",
                json={"resume_token": tok, "decision": decision},
            )
            resp.raise_for_status()
            data = resp.json()

        print("\n✗ Trop de demandes de confirmation, abandon.")
        return 2


# ---------------------------------------------------------------------------
# Entrée
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Jarvis CLI — agent IA personnel local",
    )
    parser.add_argument("intent", help="Intention en langage naturel")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/default.yaml"),
        help="Chemin du fichier de config (défaut: config/default.yaml)",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="ID de session pour conversation continue",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Nombre max d'itérations replan (défaut: 5)",
    )
    parser.add_argument(
        "--server",
        default=None,
        help="URL d'une gateway distante (ex: http://localhost:8000). "
        "Si absent, mode embedded.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Token Bearer pour l'auth API en mode remote. "
        "Si absent, lit la variable d'environnement JARVIS_API_TOKEN.",
    )

    args = parser.parse_args()
    token = args.token or os.environ.get("JARVIS_API_TOKEN")

    try:
        if args.server:
            code = asyncio.run(
                run_remote(
                    args.intent,
                    args.server,
                    args.session_id,
                    args.max_iterations,
                    token=token,
                )
            )
        else:
            code = asyncio.run(
                run_embedded(
                    args.intent,
                    args.config,
                    args.session_id,
                    args.max_iterations,
                )
            )
    except KeyboardInterrupt:
        print("\nInterruption utilisateur.")
        return 130
    except Exception as e:  # noqa: BLE001
        print(f"\n✗ Erreur : {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
