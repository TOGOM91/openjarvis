"""Tool ``run_python`` — exécute du code Python dans un subprocess isolé.

Sécurité (multi-couches) :
- **Subprocess** : pas de exec/eval dans notre process. Si le code plante
  ou fait `sys.exit(1)`, on capture proprement.
- **Timeout dur** : le subprocess est tué après N secondes (défaut 30).
- **cwd = workspace** : le code peut lire/écrire SES fichiers, mais pas
  ailleurs (modulo `os.chdir` ou paths absolus — c'est de la sandbox
  "honnête", pas une containerisation).
- **Scope ``python.exec``** : dangereux → confirmation requise à chaque
  usage côté UI.
- **Limite output** : stdout/stderr tronqués à 100 KB pour éviter de
  saturer le contexte LLM.

Ce qui n'est PAS protégé (et c'est OK au MVP local) :
- Le code peut faire des requêtes réseau, lire des fichiers via paths
  absolus, importer ce qu'il veut. C'est *ton* code Python, tu donnes
  l'autorisation à chaque fois via la confirmation.

Pour un confinement plus strict (utile pour usage remote ou multi-user),
on passera plus tard à un container Docker ou un sandbox seccomp.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import tempfile
from pathlib import Path

from jarvis.capabilities.tools.base import Tool, ToolResult, tool
from jarvis.platform.permissions import Scopes

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 30
MAX_OUTPUT_BYTES = 100 * 1024  # 100 KB


@tool(
    scopes=[Scopes.PYTHON_EXEC],
    requires_confirmation=True,
)
async def run_python(
    code: str,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    ctx=None,
) -> ToolResult:
    """Exécute du code Python dans un subprocess isolé.

    Args:
        code: code Python complet à exécuter. Peut faire des imports,
              définir des fonctions, imprimer, etc.
        timeout_s: timeout dur, le subprocess est tué après (max 300).

    Returns:
        ``data`` contient stdout. ``meta`` contient stderr, returncode,
        duration_s. ``success`` = (returncode == 0).

    Exemples :
        run_python(code="print(2+2)")
        run_python(code="import json; print(json.dumps({'x': 1}))")
        run_python(code="import pandas as pd; print(pd.__version__)")
    """
    if not isinstance(code, str) or not code.strip():
        return ToolResult.fail(error="code doit être une str non vide",
                              error_type="ValueError")

    timeout_s = max(1, min(int(timeout_s), 300))

    # Workspace = cwd du subprocess. Fallback /tmp si pas de ctx.
    cwd: Path
    if ctx is not None and ctx.settings is not None:
        cwd = Path(ctx.settings.system.workspace).expanduser()
        cwd.mkdir(parents=True, exist_ok=True)
    else:
        cwd = Path(tempfile.gettempdir())

    # Écrit le code dans un fichier temp (plus sûr que -c pour code long,
    # et plus facile à debugger : on garde le fichier en cas d'erreur).
    script_dir = cwd / ".jarvis-scripts"
    script_dir.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", dir=script_dir, delete=False, encoding="utf-8"
    ) as f:
        f.write(code)
        script_path = Path(f.name)

    env = {
        **os.environ,
        # Force UTF-8 partout (sinon Windows en cp1252 → mojibake)
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        # Pas de fichiers .pyc à côté du script
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    proc = None
    import time
    t0 = time.monotonic()
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", str(script_path),  # -I : isolated mode
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(cwd),
            env=env,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_s
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            duration = time.monotonic() - t0
            return ToolResult.fail(
                error=f"Timeout ({timeout_s}s) — process tué",
                error_type="TimeoutError",
                duration_s=duration,
            )

        duration = time.monotonic() - t0
        stdout = _decode_truncate(stdout_b)
        stderr = _decode_truncate(stderr_b)
        rc = proc.returncode if proc.returncode is not None else -1

        if rc != 0:
            err_preview = stderr[-2000:] if stderr else "(no stderr)"
            return ToolResult.fail(
                error=f"Code Python échoué (rc={rc}): {err_preview}",
                error_type="PythonError",
                stdout=stdout,
                stderr=stderr,
                returncode=rc,
                duration_s=duration,
            )

        return ToolResult.ok(
            data=stdout if stdout else "(no output)",
            stderr=stderr,
            returncode=rc,
            duration_s=duration,
        )
    finally:
        # Cleanup script temp
        try:
            script_path.unlink()
        except OSError:
            pass


def _decode_truncate(b: bytes) -> str:
    """Décode UTF-8 (avec fallback) et tronque."""
    text = b.decode("utf-8", errors="replace")
    if len(text) > MAX_OUTPUT_BYTES // 4:  # chars, pas bytes
        text = text[: MAX_OUTPUT_BYTES // 4] + f"\n…[tronqué, {len(text)} chars au total]"
    return text


def all_python_tools() -> list[Tool]:
    return [run_python]
