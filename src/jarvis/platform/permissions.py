"""Système de permissions par scopes.

Modèle :
- Un *scope* est une chaîne (ex: ``fs.read``, ``shell.exec``) déclarée dans
  ``config/permissions.yaml``.
- Chaque tool L3 déclare les scopes qu'il requiert (``tool.scopes``).
- Une *Session* porte un ensemble de scopes accordés (issus d'un rôle) plus
  d'éventuelles *élévations temporaires* avec date d'expiration.
- Le ``PermissionChecker`` retourne un ``Decision`` pour chaque demande :
  ALLOW, ALLOW_WITH_CONFIRMATION, ou DENY.

Le module est *pur* — aucune I/O, aucune dépendance vers audit ou orchestrateur.
L'audit des décisions est de la responsabilité de l'appelant (l'orchestrateur).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from jarvis.platform.errors import ConfigError, PermissionDenied

# ---------------------------------------------------------------------------
# Constantes — scopes canoniques (évite les typos)
# ---------------------------------------------------------------------------


class Scopes:
    """Constantes des scopes canoniques. Utiliser ``Scopes.FS_READ`` plutôt
    que la chaîne ``"fs.read"`` dans le code des tools.
    """

    FS_READ = "fs.read"
    FS_WRITE = "fs.write"
    FS_DELETE = "fs.delete"
    SHELL_EXEC = "shell.exec"
    BROWSER_READ = "browser.read"
    BROWSER_WRITE = "browser.write"
    DESKTOP_OBSERVE = "desktop.observe"
    DESKTOP_CONTROL = "desktop.control"
    MEMORY_READ = "memory.read"
    MEMORY_WRITE = "memory.write"
    MEMORY_DELETE = "memory.delete"
    NET_READ = "net.read"
    PYTHON_EXEC = "python.exec"


# ---------------------------------------------------------------------------
# Decision — résultat d'un check
# ---------------------------------------------------------------------------


class Decision(str, Enum):
    """Résultat d'une vérification de permission.

    - ALLOW : action autorisée, exécuter directement.
    - ALLOW_WITH_CONFIRMATION : autorisée mais nécessite confirmation user
      (scope dangereux). L'orchestrateur doit déclencher un prompt avant
      d'appeler le tool.
    - DENY : refusée. L'orchestrateur peut proposer une élévation ou abandonner.
    """

    ALLOW = "allow"
    ALLOW_WITH_CONFIRMATION = "allow_with_confirmation"
    DENY = "deny"


@dataclass(frozen=True)
class CheckResult:
    """Résultat détaillé d'un check, exploitable par l'audit."""

    decision: Decision
    missing_scopes: tuple[str, ...] = ()
    reason: str = ""

    @property
    def is_allowed(self) -> bool:
        return self.decision in (Decision.ALLOW, Decision.ALLOW_WITH_CONFIRMATION)


# ---------------------------------------------------------------------------
# Policy — chargée depuis YAML
# ---------------------------------------------------------------------------


class ScopeDefinition(BaseModel):
    """Métadonnées d'un scope déclaré dans permissions.yaml."""

    description: str = ""
    dangerous: bool = False


class RoleDefinition(BaseModel):
    """Un rôle : un bundle de scopes."""

    scopes: list[str] = Field(default_factory=list)


class DefaultSession(BaseModel):
    """Politique appliquée au démarrage d'une session."""

    role: str = "default"
    max_elevation_duration_s: int = Field(default=1800, ge=1)


class PermissionPolicy(BaseModel):
    """Politique de permissions chargée depuis permissions.yaml."""

    scopes: dict[str, ScopeDefinition] = Field(default_factory=dict)
    roles: dict[str, RoleDefinition] = Field(default_factory=dict)
    default_session: DefaultSession = Field(default_factory=DefaultSession)
    # Scopes automatiquement filtrés en contexte REMOTE.
    # Ex : ["desktop.control", "shell.exec"] — un attaquant qui obtient un
    # token API ne pourra pas faire bouger la souris ni exécuter du shell,
    # sauf si l'utilisateur élève explicitement ces scopes (mécanisme
    # d'élévation existant, soumis à confirmation côté UI).
    remote_blocked_scopes: list[str] = Field(default_factory=list)

    @field_validator("roles")
    @classmethod
    def _validate_roles_reference_known_scopes(
        cls, v: dict[str, RoleDefinition], info: Any
    ) -> dict[str, RoleDefinition]:
        scopes_dict = info.data.get("scopes", {})
        if not scopes_dict:
            return v
        known = set(scopes_dict.keys())
        for role_name, role in v.items():
            unknown = set(role.scopes) - known
            if unknown:
                raise ValueError(
                    f"Rôle '{role_name}' référence des scopes inconnus : "
                    f"{sorted(unknown)}. Scopes déclarés : {sorted(known)}"
                )
        return v

    @classmethod
    def load(cls, path: str | Path) -> PermissionPolicy:
        """Charge la policy depuis un fichier YAML."""
        p = Path(path)
        if not p.exists():
            raise ConfigError(
                f"Fichier de permissions introuvable : {p}",
                context={"path": str(p)},
            )
        try:
            with p.open("r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            raise ConfigError(
                f"YAML invalide dans {p} : {e}",
                context={"path": str(p)},
            ) from e
        try:
            return cls.model_validate(raw)
        except Exception as e:  # noqa: BLE001
            raise ConfigError(
                f"Politique de permissions invalide : {e}",
                context={"path": str(p)},
            ) from e

    def scopes_of_role(self, role_name: str) -> frozenset[str]:
        """Retourne les scopes accordés par un rôle."""
        if role_name not in self.roles:
            raise ConfigError(
                f"Rôle inconnu : '{role_name}'. Rôles disponibles : {sorted(self.roles.keys())}",
                context={"role": role_name},
            )
        return frozenset(self.roles[role_name].scopes)

    def is_dangerous(self, scope: str) -> bool:
        """Indique si un scope est marqué dangereux (force la confirmation)."""
        defn = self.scopes.get(scope)
        return bool(defn and defn.dangerous)


# ---------------------------------------------------------------------------
# Session — état runtime des permissions d'un user/conversation
# ---------------------------------------------------------------------------


@dataclass
class Elevation:
    """Une élévation temporaire ajoutant des scopes à une session."""

    scopes: frozenset[str]
    expires_at: float  # epoch seconds
    reason: str = ""

    def is_active(self, now: float | None = None) -> bool:
        now = now if now is not None else time.time()
        return now < self.expires_at


@dataclass
class Session:
    """Session de permissions runtime.

    Composée :
    - d'un rôle de base (scopes permanents pour la session),
    - de zéro ou plusieurs élévations temporaires datées.

    Les élévations expirées sont automatiquement filtrées à chaque appel
    de ``active_scopes()`` — pas besoin de tâche de nettoyage.
    """

    session_id: str
    role: str
    base_scopes: frozenset[str]
    elevations: list[Elevation] = field(default_factory=list)

    def active_scopes(self, now: float | None = None) -> frozenset[str]:
        """Union des scopes de base et des élévations non expirées."""
        now = now if now is not None else time.time()
        scopes: set[str] = set(self.base_scopes)
        for elev in self.elevations:
            if elev.is_active(now):
                scopes |= elev.scopes
        return frozenset(scopes)

    def has_scope(self, scope: str, now: float | None = None) -> bool:
        return scope in self.active_scopes(now)


# ---------------------------------------------------------------------------
# Contexte de requête : local vs remote
# ---------------------------------------------------------------------------


class RequestContext(str, Enum):
    """Origine de la requête, affecte les scopes accordés dynamiquement.

    - LOCAL  : appel depuis 127.0.0.1 / socket Unix (machine où tourne Jarvis).
    - REMOTE : appel depuis une autre machine (LAN, Tailscale, etc.).

    Certains scopes (typiquement ``desktop.control``) sont automatiquement
    filtrés en mode REMOTE même si le rôle de la session les inclut.
    L'idée : éviter qu'un attaquant qui a obtenu un token puisse contrôler
    la machine physique à distance. L'utilisateur garde la possibilité
    d'élever explicitement ces scopes (mécanisme d'élévation existant).
    """

    LOCAL = "local"
    REMOTE = "remote"


# ---------------------------------------------------------------------------
# PermissionChecker — service pur
# ---------------------------------------------------------------------------


class PermissionChecker:
    """Vérificateur de permissions. Pur, sans état mutable, sans I/O.

    Usage :
        checker = PermissionChecker(policy)
        result = checker.check(session, required_scopes=["fs.write"])
        if result.decision is Decision.DENY:
            ...
    """

    def __init__(self, policy: PermissionPolicy) -> None:
        self.policy = policy

    def check(
        self,
        session: Session,
        required_scopes: list[str] | tuple[str, ...] | frozenset[str],
        now: float | None = None,
        context: RequestContext = RequestContext.LOCAL,
    ) -> CheckResult:
        """Évalue si une session peut effectuer une action requérant ces scopes.

        Logique :
        1. Si aucun scope requis → ALLOW.
        2. Si ``context == REMOTE`` ET qu'un scope requis est dans
           ``policy.remote_blocked_scopes`` → DENY (le filtrage est strict
           côté gateway pour éviter qu'un attaquant remote ne contrôle
           l'écran via simple token).
        3. S'il manque des scopes → DENY (avec la liste des manquants).
        4. Sinon, si au moins un scope est marqué ``dangerous`` →
           ALLOW_WITH_CONFIRMATION.
        5. Sinon → ALLOW.
        """
        required = set(required_scopes)
        if not required:
            return CheckResult(Decision.ALLOW, reason="aucun scope requis")

        # Filtrage contexte remote
        if context is RequestContext.REMOTE:
            blocked = set(self.policy.remote_blocked_scopes) & required
            if blocked:
                return CheckResult(
                    Decision.DENY,
                    missing_scopes=tuple(sorted(blocked)),
                    reason=(
                        f"scopes interdits en mode remote : {sorted(blocked)}. "
                        "Utiliser une session locale ou une élévation explicite."
                    ),
                )

        active = session.active_scopes(now)
        missing = required - active
        if missing:
            return CheckResult(
                Decision.DENY,
                missing_scopes=tuple(sorted(missing)),
                reason=f"scopes manquants : {sorted(missing)}",
            )
        has_dangerous = any(self.policy.is_dangerous(s) for s in required)
        if has_dangerous:
            return CheckResult(
                Decision.ALLOW_WITH_CONFIRMATION,
                reason="contient au moins un scope dangereux",
            )
        return CheckResult(Decision.ALLOW)

    def assert_allowed(
        self,
        session: Session,
        required_scopes: list[str] | tuple[str, ...] | frozenset[str],
        action_name: str = "<unknown>",
    ) -> CheckResult:
        """Variante stricte : lève ``PermissionDenied`` en cas de refus.

        Utile pour les appels où on ne sait pas gérer ALLOW_WITH_CONFIRMATION
        (par exemple côté tool, après que l'orchestrateur a déjà obtenu la
        confirmation).
        """
        result = self.check(session, required_scopes)
        if result.decision is Decision.DENY:
            raise PermissionDenied(
                f"Action '{action_name}' refusée : {result.reason}",
                context={
                    "action": action_name,
                    "required": sorted(required_scopes),
                    "missing": list(result.missing_scopes),
                    "session_id": session.session_id,
                    "role": session.role,
                },
            )
        return result


# ---------------------------------------------------------------------------
# Factory — création d'une session à partir d'une policy
# ---------------------------------------------------------------------------


def create_default_session(
    policy: PermissionPolicy, session_id: str
) -> Session:
    """Crée une session conforme à ``default_session`` de la policy."""
    role = policy.default_session.role
    return Session(
        session_id=session_id,
        role=role,
        base_scopes=policy.scopes_of_role(role),
    )


def grant_elevation(
    policy: PermissionPolicy,
    session: Session,
    scopes: list[str] | tuple[str, ...],
    duration_s: int,
    reason: str = "",
    now: float | None = None,
) -> Elevation:
    """Ajoute une élévation temporaire à une session.

    Raises:
        PermissionDenied: si la durée dépasse ``max_elevation_duration_s``,
            ou si un scope demandé n'existe pas dans la policy.
    """
    max_duration = policy.default_session.max_elevation_duration_s
    if duration_s > max_duration:
        raise PermissionDenied(
            f"Élévation trop longue : {duration_s}s > max {max_duration}s",
            context={"requested_s": duration_s, "max_s": max_duration},
        )
    if duration_s <= 0:
        raise PermissionDenied(
            f"Durée d'élévation invalide : {duration_s}s",
            context={"requested_s": duration_s},
        )
    unknown = set(scopes) - set(policy.scopes.keys())
    if unknown:
        raise PermissionDenied(
            f"Scopes inconnus dans l'élévation : {sorted(unknown)}",
            context={"unknown": sorted(unknown)},
        )
    now = now if now is not None else time.time()
    elev = Elevation(
        scopes=frozenset(scopes),
        expires_at=now + duration_s,
        reason=reason,
    )
    session.elevations.append(elev)
    return elev
