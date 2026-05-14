"""Journal d'audit append-only au format JSONL.

Principe : chaque action exécutée par le système (tool call, élévation,
décision de permission, erreur d'orchestration…) écrit une ligne JSON
auto-suffisante dans un fichier append-only.

Pourquoi JSONL et pas SQLite ?
- Impossible à corrompre par un crash en plein write : la dernière ligne
  peut être tronquée, mais les précédentes sont intactes (l'écriture est
  toujours en fin de fichier, suivie d'un fsync).
- Lisible avec ``tail -f``, ``grep``, ``jq`` — aucune dépendance externe
  pour l'investiguer en cas d'incident.
- Append pur = pas de verrou exclusif global sur la base, débit élevé.

Pour les requêtes structurées (recherche par session_id, par event_type),
on importera ce JSONL dans la mémoire épisodique SQLite — qui est une
projection requêtable du journal, pas la source de vérité.

Schéma d'un événement (stable, ne pas casser sans ADR) :
    {
      "ts":         "2026-05-12T10:00:00.123456Z",   # ISO 8601 UTC
      "event_type": "tool.call",                      # cf EventType
      "session_id": "sess-abc123",
      "payload":    { ... }                           # libre, dépend du type
    }
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, TextIO

from jarvis.platform.errors import AuditError


# ---------------------------------------------------------------------------
# Schéma d'événement
# ---------------------------------------------------------------------------


class EventType(str, Enum):
    """Types d'événements audités. Liste extensible sans casser le format."""

    # Permissions
    PERMISSION_CHECK = "permission.check"
    ELEVATION_GRANTED = "elevation.granted"
    PERMISSION_DENIED = "permission.denied"

    # Tools
    TOOL_CALL_START = "tool.call.start"
    TOOL_CALL_END = "tool.call.end"
    TOOL_CALL_ERROR = "tool.call.error"

    # Orchestration
    CYCLE_START = "cycle.start"
    CYCLE_END = "cycle.end"
    PLAN_GENERATED = "plan.generated"
    VERIFICATION = "verification"
    REPLAN = "replan"

    # Génériques
    SYSTEM = "system"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------


class AuditLogger:
    """Logger d'audit append-only JSONL.

    Usage :
        logger = AuditLogger(path=Path("/data/audit.jsonl"), rotation_size_mb=100)
        logger.log(EventType.TOOL_CALL_START, session_id="s1", payload={...})
        logger.close()

    Ou en contexte :
        with AuditLogger(path=...) as logger:
            logger.log(...)

    Thread-safe : un lock interne sérialise les écritures.
    """

    def __init__(
        self,
        path: Path,
        rotation_size_mb: int = 100,
        enabled: bool = True,
    ) -> None:
        self.path = Path(path)
        self.rotation_size_bytes = rotation_size_mb * 1024 * 1024
        self.enabled = enabled
        self._lock = threading.Lock()
        self._fh: TextIO | None = None
        if self.enabled:
            self._open()

    # ---------------------- API publique ----------------------------------
    def log(
        self,
        event_type: EventType | str,
        session_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Écrit un événement. Bloquant jusqu'au fsync.

        Raises:
            AuditError: si l'écriture échoue. *Bloquant volontairement* :
                une action non auditée ne doit pas s'exécuter silencieusement.
        """
        if not self.enabled:
            return
        event = self._build_event(event_type, session_id, payload)
        line = json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
        with self._lock:
            if self._fh is None:
                raise AuditError(
                    "AuditLogger fermé",
                    context={"path": str(self.path)},
                )
            try:
                self._fh.write(line)
                self._fh.flush()
                os.fsync(self._fh.fileno())
            except OSError as e:
                raise AuditError(
                    f"Écriture audit échouée : {e}",
                    context={"path": str(self.path)},
                ) from e
            self._maybe_rotate()

    def close(self) -> None:
        """Ferme le handle de fichier. Idempotent."""
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.close()
                finally:
                    self._fh = None

    def __enter__(self) -> AuditLogger:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # ---------------------- Construction d'événement ----------------------
    @staticmethod
    def _build_event(
        event_type: EventType | str,
        session_id: str | None,
        payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Construit la structure stable d'un événement.

        Le timestamp utilise time.time() converti en UTC pour la précision
        microseconde et l'absence d'ambiguïté de fuseau.
        """
        et = event_type.value if isinstance(event_type, EventType) else str(event_type)
        return {
            "ts": _utc_now_iso(),
            "event_type": et,
            "session_id": session_id,
            "payload": payload or {},
        }

    # ---------------------- File handling + rotation ---------------------
    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Mode "a" : append pur, atomique sur POSIX pour les writes < PIPE_BUF.
        # encoding utf-8 explicite pour portabilité.
        self._fh = self.path.open("a", encoding="utf-8")

    def _maybe_rotate(self) -> None:
        """Vérifie la taille et rotation si seuil dépassé. Appelé sous _lock."""
        if self._fh is None:
            return
        try:
            size = self._fh.tell()
        except OSError:
            return
        if size < self.rotation_size_bytes:
            return
        # Rotation : on ferme, on renomme, on rouvre.
        self._fh.close()
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        rotated = self.path.with_name(f"{self.path.name}.{ts}")
        # Si la cible existe déjà (rotation rapide), on suffixe.
        counter = 0
        while rotated.exists():
            counter += 1
            rotated = self.path.with_name(f"{self.path.name}.{ts}.{counter}")
        os.replace(self.path, rotated)
        self._open()


# ---------------------------------------------------------------------------
# Lecture du journal — utilitaire pour tests, debug, projection vers SQLite
# ---------------------------------------------------------------------------


def read_audit_log(path: Path) -> Iterator[dict[str, Any]]:
    """Itère sur les événements d'un fichier d'audit.

    Les lignes malformées (JSON cassé) sont *ignorées* avec un événement
    synthétique ``{"event_type": "audit.malformed", "raw": <ligne>}``.
    On ne lève pas d'exception : un fichier d'audit ne doit jamais être un
    SPOF pour l'analyse des autres événements.
    """
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield {"event_type": "audit.malformed", "raw": line}


def _utc_now_iso() -> str:
    """Retourne la date courante en ISO 8601 UTC, précision microseconde.

    Format : '2026-05-12T10:00:00.123456Z'
    Toujours suffixe 'Z' (Zulu/UTC), jamais '+00:00' — plus court, sans ambiguïté.
    """
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )
