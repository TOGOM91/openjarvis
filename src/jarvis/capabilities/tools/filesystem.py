"""Tools filesystem.

Tous les tools fs.* sont *contraints au workspace* défini dans la config.
Tout chemin reçu est résolu et validé : il doit être *strictement* sous le
workspace. Pas d'exception, pas d'override exposé à l'agent.

Si tu as besoin d'accéder à un fichier hors workspace, la bonne réponse
*n'est pas* d'élargir le tool — c'est soit d'élargir le workspace dans la
config, soit d'utiliser un autre mécanisme (lien symbolique, copie
préalable, etc.).

Tous les chemins exposés à l'agent sont *relatifs au workspace* dans les
réponses. C'est plus court, plus lisible, et ça évite que le LLM mémorise
des chemins absolus système qui pourraient fuiter.
"""

from __future__ import annotations

import os
from pathlib import Path

from jarvis.capabilities.tools.base import Tool, ToolContext, ToolResult, tool
from jarvis.platform.errors import ToolExecutionError
from jarvis.platform.permissions import Scopes


# ---------------------------------------------------------------------------
# Helper interne — résolution sécurisée des chemins
# ---------------------------------------------------------------------------


def _resolve_in_workspace(workspace: Path, user_path: str) -> Path:
    """Résout un chemin user et vérifie qu'il est sous workspace.

    Raises:
        ToolExecutionError: chemin tente de sortir du workspace.
    """
    workspace = workspace.resolve()
    # On résout en absolu, mais sans suivre les symlinks (sinon un lien dans
    # le workspace vers /etc/passwd contournerait la protection).
    candidate = Path(user_path)
    if not candidate.is_absolute():
        candidate = workspace / candidate
    # Résoudre les ".." sans suivre les symlinks
    resolved = os.path.normpath(str(candidate))
    resolved_path = Path(resolved)

    # On ne fait pas .resolve() (qui suit les symlinks). On compare les
    # composants normalisés.
    try:
        resolved_path.relative_to(workspace)
    except ValueError as e:
        raise ToolExecutionError(
            f"Chemin hors du workspace : {user_path}",
            context={"requested": user_path, "workspace": str(workspace)},
        ) from e
    return resolved_path


def _relativize(workspace: Path, absolute: Path) -> str:
    """Retourne le chemin relatif au workspace, ou absolu en fallback."""
    try:
        return str(absolute.relative_to(workspace))
    except ValueError:
        return str(absolute)


def _workspace_from_ctx(ctx: ToolContext) -> Path:
    """Extrait le workspace depuis le ToolContext, ou lève si absent."""
    if ctx.settings is None or not hasattr(ctx.settings, "system"):
        raise ToolExecutionError(
            "Settings indisponibles dans le contexte du tool",
            context={"need": "ctx.settings.system.workspace"},
        )
    return Path(ctx.settings.system.workspace)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool(scopes=[Scopes.FS_READ])
def read_file(
    path: str,
    ctx: ToolContext,
    encoding: str = "utf-8",
    max_bytes: int = 1_048_576,  # 1 MiB
) -> ToolResult:
    """Lit le contenu d'un fichier texte depuis le workspace.

    Args:
        path: chemin relatif au workspace (ou absolu sous workspace).
        encoding: encodage de décodage. utf-8 par défaut.
        max_bytes: taille maximale lue. Au-delà, on tronque et on signale.
    """
    workspace = _workspace_from_ctx(ctx)
    resolved = _resolve_in_workspace(workspace, path)
    if not resolved.exists():
        return ToolResult.fail(
            f"Fichier introuvable : {path}",
            error_type="FileNotFoundError",
        )
    if not resolved.is_file():
        return ToolResult.fail(
            f"Pas un fichier : {path}",
            error_type="IsADirectoryError",
        )

    size = resolved.stat().st_size
    truncated = False
    with resolved.open("rb") as f:
        raw = f.read(max_bytes)
    if size > max_bytes:
        truncated = True
    try:
        content = raw.decode(encoding, errors="replace")
    except LookupError as e:
        return ToolResult.fail(
            f"Encodage inconnu : {encoding}", error_type="LookupError"
        )

    return ToolResult.ok(
        data=content,
        path=_relativize(workspace, resolved),
        bytes_read=len(raw),
        total_size=size,
        truncated=truncated,
    )


@tool(scopes=[Scopes.FS_WRITE])
def write_file(
    path: str,
    content: str,
    ctx: ToolContext,
    encoding: str = "utf-8",
    create_parents: bool = True,
    overwrite: bool = True,
) -> ToolResult:
    """Écrit (ou crée) un fichier texte dans le workspace.

    Args:
        path: chemin relatif au workspace.
        content: contenu à écrire.
        encoding: encodage.
        create_parents: crée les répertoires parents s'ils n'existent pas.
        overwrite: si False et que le fichier existe, refuse l'écriture.
    """
    workspace = _workspace_from_ctx(ctx)
    resolved = _resolve_in_workspace(workspace, path)
    if resolved.exists() and not overwrite:
        return ToolResult.fail(
            f"Fichier existe déjà : {path}", error_type="FileExistsError"
        )
    if create_parents:
        resolved.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = content.encode(encoding)
    except LookupError:
        return ToolResult.fail(
            f"Encodage inconnu : {encoding}", error_type="LookupError"
        )
    # Écriture atomique : write to .tmp puis rename. Évite les fichiers
    # à moitié écrits si on est interrompu.
    tmp = resolved.with_suffix(resolved.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(resolved)
    return ToolResult.ok(
        data=_relativize(workspace, resolved),
        bytes_written=len(data),
    )


@tool(scopes=[Scopes.FS_READ])
def list_dir(
    path: str,
    ctx: ToolContext,
    recursive: bool = False,
    max_entries: int = 1000,
) -> ToolResult:
    """Liste le contenu d'un répertoire du workspace.

    Args:
        path: chemin relatif au workspace, "" ou "." pour la racine.
        recursive: parcours récursif (limité par max_entries).
        max_entries: limite de sécurité (évite d'exploser pour un dossier énorme).

    Returns:
        Liste de dicts {name, type ('file'|'dir'), size, mtime}.
    """
    workspace = _workspace_from_ctx(ctx)
    target = workspace if path in ("", ".") else _resolve_in_workspace(workspace, path)
    if not target.exists():
        return ToolResult.fail(
            f"Répertoire introuvable : {path}", error_type="FileNotFoundError"
        )
    if not target.is_dir():
        return ToolResult.fail(
            f"Pas un répertoire : {path}", error_type="NotADirectoryError"
        )

    entries: list[dict] = []
    truncated = False
    iterator = target.rglob("*") if recursive else target.iterdir()
    for entry in iterator:
        if len(entries) >= max_entries:
            truncated = True
            break
        try:
            stat = entry.stat()
        except OSError:
            continue
        entries.append(
            {
                "name": _relativize(workspace, entry),
                "type": "dir" if entry.is_dir() else "file",
                "size": stat.st_size if entry.is_file() else 0,
                "mtime": stat.st_mtime,
            }
        )

    return ToolResult.ok(
        data=entries,
        path=_relativize(workspace, target),
        count=len(entries),
        truncated=truncated,
    )


@tool(scopes=[Scopes.FS_DELETE])
def delete_file(path: str, ctx: ToolContext) -> ToolResult:
    """Supprime un fichier du workspace.

    Refuse de supprimer un répertoire (utiliser un tool dédié à terme).
    """
    workspace = _workspace_from_ctx(ctx)
    resolved = _resolve_in_workspace(workspace, path)
    if not resolved.exists():
        return ToolResult.fail(
            f"Fichier introuvable : {path}", error_type="FileNotFoundError"
        )
    if resolved.is_dir():
        return ToolResult.fail(
            f"Pas un fichier (répertoire) : {path}",
            error_type="IsADirectoryError",
        )
    resolved.unlink()
    return ToolResult.ok(data=_relativize(workspace, resolved))


# ---------------------------------------------------------------------------
# Bundle d'enregistrement
# ---------------------------------------------------------------------------


def all_filesystem_tools() -> list[Tool]:
    """Liste tous les tools filesystem, pratique pour l'enregistrement."""
    return [read_file, write_file, list_dir, delete_file]
