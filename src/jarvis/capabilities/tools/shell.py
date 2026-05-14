"""Tool d'exécution shell — whitelist stricte.

Design :
- ``run_shell`` ne prend pas une chaîne de commande mais une **liste**
  ``[exe, arg1, arg2, ...]``. Pas d'interprétation shell.
- L'exécutable doit être dans une **whitelist** (paramétrable via le tool,
  défaut conservateur).
- L'exécution passe par le ``Sandbox`` de la L1 — donc cwd contraint au
  workspace, timeout, env minimal, killpg en cas de timeout.
- Pas de pipes, pas de redirections, pas d'expansion glob. Si tu veux ça,
  utilise plusieurs appels de tools chaînés par l'orchestrateur.

Whitelist par défaut (sûre, lectures) :
    ls, cat, head, tail, wc, find, grep, echo, pwd, date, file, stat

Pour étendre, on ajoutera à terme un mécanisme de plugins/whitelist
configurable depuis ``config/tools.yaml``.
"""

from __future__ import annotations
import platform

from jarvis.capabilities.tools.base import Tool, ToolContext, ToolResult, tool
from jarvis.platform.errors import ToolExecutionError
from jarvis.platform.permissions import Scopes


# Whitelist par défaut. Volontairement restrictive au MVP.
_IS_WINDOWS: bool = platform.system() == "Windows"

DEFAULT_SHELL_WHITELIST: frozenset[str] = frozenset(
    {
        "ls", "cat", "head", "tail", "wc", "find", "grep",
        "echo", "pwd", "date", "file", "stat", "which",
    } | ({"cmd"} if _IS_WINDOWS else set())
)


@tool(scopes=[Scopes.SHELL_EXEC])
def run_shell(
    cmd: list[str],
    ctx: ToolContext,
    timeout_s: int = 30,
) -> ToolResult:
    """Exécute une commande dans un sandbox contraint au workspace.

    Args:
        cmd: liste [exécutable, arg1, arg2, ...]. Le premier élément doit
            être dans la whitelist. Pas de shell interpretation.
        timeout_s: timeout (max 300s côté tool, plus côté sandbox).

    Returns:
        ToolResult avec data = stdout, meta = {stderr, returncode,
        duration_s, timed_out}.
    """
    if ctx.sandbox is None:
        return ToolResult.fail(
            "Sandbox non disponible dans le contexte",
            error_type="ConfigurationError",
        )
    if not cmd:
        return ToolResult.fail(
            "Commande vide", error_type="ValueError"
        )

    exe = cmd[0]
    if exe not in DEFAULT_SHELL_WHITELIST:
        return ToolResult.fail(
            f"Commande non autorisée : '{exe}'. "
            f"Whitelist : {sorted(DEFAULT_SHELL_WHITELIST)}",
            error_type="PermissionDenied",
            requested=exe,
            allowed=sorted(DEFAULT_SHELL_WHITELIST),
        )

    if timeout_s < 1 or timeout_s > 300:
        return ToolResult.fail(
            f"timeout_s hors limites [1..300] : {timeout_s}",
            error_type="ValueError",
        )

    try:
        sandbox_result = ctx.sandbox.run(cmd, timeout_s=timeout_s)
    except ToolExecutionError:
        # Laisser remonter à execute_tool_func qui l'enveloppe
        raise
    except Exception as e:  # noqa: BLE001
        return ToolResult.fail(
            f"Erreur sandbox : {e}",
            error_type=type(e).__name__,
        )

    success = sandbox_result.succeeded
    return ToolResult(
        success=success,
        data=sandbox_result.stdout if success else "",
        error=(
            sandbox_result.stderr.strip()
            if not success
            else ""
        ),
        error_type="ShellError" if not success else "",
        meta={
            "stderr": sandbox_result.stderr,
            "returncode": sandbox_result.returncode,
            "timed_out": sandbox_result.timed_out,
            "duration_s": sandbox_result.duration_s,
            "cmd": list(sandbox_result.cmd),
        },
    )


def all_shell_tools() -> list[Tool]:
    return [run_shell]
