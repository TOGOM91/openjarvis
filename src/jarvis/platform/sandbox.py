"""Exécution de subprocess sandboxés.

Sert de fondation à tout tool L3 qui doit exécuter un programme externe :
``run_shell``, conversion de fichier via ffmpeg, scripts utilisateurs, etc.

Contraintes appliquées :
- ``cwd`` validé contre une racine autorisée (typiquement le workspace).
  Empêche un tool de remonter via ``..`` ou pointer ``/etc``.
- ``timeout`` strict avec kill du process (et de ses enfants sur POSIX).
- Limite mémoire via ``setrlimit`` sur POSIX. Sur Windows, ignorée et signalée
  dans le résultat (les limites Windows utiliseront Job Objects côté L2).
- Aucune interprétation shell par défaut : ``cmd`` est une **liste**
  d'arguments, pas une chaîne. Tout passage à ``shell=True`` est explicite et
  doit être gated par une whitelist en L3.

Le module ne fait *pas* de whitelist de commandes — c'est de la logique métier
qui appartient à la couche tools (L3). Ici on ne propose que la primitive
d'exécution contrainte.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jarvis.platform.errors import SandboxError

# ``resource`` est un module POSIX (Linux/macOS) inexistant sur Windows.
# On ne l'importe qu'en fonction, là où on l'utilise.
_IS_WINDOWS = platform.system() == "Windows"


# ---------------------------------------------------------------------------
# Résultat
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SandboxResult:
    """Résultat immuable d'une exécution sandboxée."""

    cmd: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool
    cwd: str
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def succeeded(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def to_dict(self) -> dict[str, Any]:
        """Pour l'audit log."""
        return {
            "cmd": list(self.cmd),
            "returncode": self.returncode,
            "stdout_len": len(self.stdout),
            "stderr_len": len(self.stderr),
            "duration_s": round(self.duration_s, 3),
            "timed_out": self.timed_out,
            "cwd": self.cwd,
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class Sandbox:
    """Exécuteur de subprocess contraint.

    Usage :
        sandbox = Sandbox(workspace=Path("/home/me/jarvis_workspace"),
                          default_timeout_s=30, max_memory_mb=1024)
        result = sandbox.run(["ls", "-la"])

    Sécurité :
    - ``cwd`` est obligatoirement sous ``workspace`` (sauf si ``allow_outside_workspace=True``).
    - ``cmd`` est une liste — pas de shell interpretation par défaut.
    - Pas d'env hérité par défaut : on passe un env minimal contrôlé.
    """

    # Variables d'environnement minimales nécessaires pour qu'un binaire
    # courant fonctionne. PATH est requis pour résoudre l'exécutable.
    _MIN_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "HOME", "USER")

    def __init__(
        self,
        workspace: Path,
        default_timeout_s: int = 30,
        max_memory_mb: int = 0,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.default_timeout_s = default_timeout_s
        self.max_memory_mb = max_memory_mb

    # ---------------------- API publique ----------------------------------
    def run(
        self,
        cmd: list[str] | tuple[str, ...],
        cwd: Path | str | None = None,
        timeout_s: int | None = None,
        env: dict[str, str] | None = None,
        allow_outside_workspace: bool = False,
        stdin: str | None = None,
    ) -> SandboxResult:
        """Exécute une commande sandboxée et retourne son résultat.

        Args:
            cmd: commande sous forme de liste d'arguments. Ex: ``["ls", "-la"]``.
                Le premier élément doit être un exécutable absolu OU résoluble
                via PATH.
            cwd: répertoire de travail. Doit être sous ``workspace``, sauf
                ``allow_outside_workspace=True``.
            timeout_s: timeout. Défaut : ``default_timeout_s``.
            env: variables d'environnement supplémentaires/écrasantes. Si None,
                seul un set minimal (PATH, LANG, HOME, USER) est passé.
            allow_outside_workspace: bypass de la contrainte cwd, à utiliser
                avec extrême prudence (par exemple pour lire un fichier système).
            stdin: chaîne envoyée sur l'entrée standard du process.

        Returns:
            SandboxResult avec stdout/stderr/returncode/timed_out.

        Raises:
            SandboxError: cmd invalide, cwd hors workspace, exécutable
                introuvable, ou erreur OS au lancement.
        """
        cmd_tuple = tuple(cmd)
        if not cmd_tuple:
            raise SandboxError("Commande vide", context={"cmd": []})
        if not all(isinstance(a, str) for a in cmd_tuple):
            raise SandboxError(
                "Tous les arguments doivent être des strings",
                context={"cmd": list(cmd_tuple)},
            )

        # Résolution du cwd
        resolved_cwd = self._resolve_cwd(cwd, allow_outside_workspace)

        # Résolution de l'exécutable
        executable = self._resolve_executable(cmd_tuple[0])

        # Environnement minimal contrôlé
        run_env = self._build_env(env)

        timeout = timeout_s if timeout_s is not None else self.default_timeout_s
        notes: list[str] = []

        # Limites de ressources (POSIX uniquement)
        preexec = None
        if platform.system() != "Windows" and self.max_memory_mb > 0:
            preexec = self._make_rlimit_preexec()
        elif self.max_memory_mb > 0:
            notes.append("max_memory_mb ignorée sur Windows (utiliser Job Objects côté L2)")

        # start_new_session=True (POSIX) : nouveau process group → kill -PG
        # killpg pour tuer aussi les enfants.
        start_new_session = platform.system() != "Windows"

        started = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.Popen(
                [executable, *cmd_tuple[1:]],
                cwd=str(resolved_cwd),
                env=run_env,
                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=preexec,
                start_new_session=start_new_session,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as e:
            raise SandboxError(
                f"Lancement subprocess échoué : {e}",
                context={"cmd": list(cmd_tuple), "executable": executable},
            ) from e

        try:
            stdout, stderr = proc.communicate(input=stdin, timeout=timeout)
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            self._kill_tree(proc)
            try:
                stdout, stderr = proc.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", ""
            returncode = -1
            notes.append(f"timeout atteint après {timeout}s")

        duration = time.monotonic() - started

        return SandboxResult(
            cmd=cmd_tuple,
            returncode=returncode,
            stdout=stdout or "",
            stderr=stderr or "",
            duration_s=duration,
            timed_out=timed_out,
            cwd=str(resolved_cwd),
            notes=tuple(notes),
        )

    # ---------------------- Helpers internes ------------------------------
    def _resolve_cwd(
        self, cwd: Path | str | None, allow_outside: bool
    ) -> Path:
        if cwd is None:
            return self.workspace
        resolved = Path(cwd).resolve()
        if allow_outside:
            return resolved
        # Vérifier que resolved est bien sous workspace (ou égal)
        try:
            resolved.relative_to(self.workspace)
        except ValueError as e:
            raise SandboxError(
                f"cwd '{resolved}' hors du workspace '{self.workspace}'",
                context={"cwd": str(resolved), "workspace": str(self.workspace)},
            ) from e
        if not resolved.exists():
            raise SandboxError(
                f"cwd inexistant : {resolved}",
                context={"cwd": str(resolved)},
            )
        return resolved

    @staticmethod
    def _resolve_executable(name: str) -> str:
        """Cherche l'exécutable. Accepte un chemin absolu ou un nom dans PATH."""
        if os.path.isabs(name):
            if not os.path.isfile(name):
                raise SandboxError(
                    f"Exécutable introuvable : {name}",
                    context={"executable": name},
                )
            return name
        found = shutil.which(name)
        if found is None:
            raise SandboxError(
                f"Exécutable introuvable dans PATH : {name}",
                context={"executable": name},
            )
        return found

    def _build_env(self, override: dict[str, str] | None) -> dict[str, str]:
        """Construit un env minimal. PATH est obligatoire."""
        base: dict[str, str] = {}
        for k in self._MIN_ENV_KEYS:
            if k in os.environ:
                base[k] = os.environ[k]
        if "PATH" not in base:
            # Fallback raisonnable
            base["PATH"] = "/usr/local/bin:/usr/bin:/bin"
        if override:
            base.update(override)
        return base

    def _make_rlimit_preexec(self) -> Any:
        """Crée une fonction preexec qui applique setrlimit dans l'enfant."""
        max_bytes = self.max_memory_mb * 1024 * 1024

        def _set_limits() -> None:  # pragma: no cover - exécuté dans le child
            try:
                import resource  # POSIX only — ne sera jamais appelé sur Windows
                resource.setrlimit(resource.RLIMIT_AS, (max_bytes, max_bytes))
            except (ImportError, OSError, ValueError):
                pass

        return _set_limits

    @staticmethod
    def _kill_tree(proc: subprocess.Popen[str]) -> None:
        """Tue le process group complet sur POSIX, fallback terminate sinon."""
        if platform.system() != "Windows":
            try:
                os.killpg(os.getpgid(proc.pid), 9)  # SIGKILL au groupe
                return
            except (ProcessLookupError, PermissionError):
                pass
        try:
            proc.kill()
        except ProcessLookupError:
            pass
