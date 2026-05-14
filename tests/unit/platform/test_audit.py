"""Tests de l'audit logger JSONL."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from jarvis.platform.audit import AuditLogger, EventType, read_audit_log
from jarvis.platform.errors import AuditError


# ---------------------------------------------------------------------------
# Écriture basique
# ---------------------------------------------------------------------------


class TestBasicWriting:
    def test_writes_one_event_per_line(self, tmp_path: Path) -> None:
        log_path = tmp_path / "audit.jsonl"
        with AuditLogger(log_path) as logger:
            logger.log(EventType.SYSTEM, session_id="s1", payload={"msg": "hello"})
            logger.log(EventType.SYSTEM, session_id="s1", payload={"msg": "world"})

        lines = log_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        for line in lines:
            evt = json.loads(line)
            assert "ts" in evt
            assert evt["event_type"] == "system"
            assert evt["session_id"] == "s1"

    def test_event_schema_is_stable(self, tmp_path: Path) -> None:
        log_path = tmp_path / "audit.jsonl"
        with AuditLogger(log_path) as logger:
            logger.log(EventType.TOOL_CALL_START, session_id="s1", payload={"x": 1})
        evt = json.loads(log_path.read_text().strip())
        assert set(evt.keys()) == {"ts", "event_type", "session_id", "payload"}

    def test_payload_defaults_to_empty_dict(self, tmp_path: Path) -> None:
        log_path = tmp_path / "audit.jsonl"
        with AuditLogger(log_path) as logger:
            logger.log(EventType.SYSTEM)
        evt = json.loads(log_path.read_text().strip())
        assert evt["payload"] == {}
        assert evt["session_id"] is None

    def test_accepts_string_event_type(self, tmp_path: Path) -> None:
        """Doit accepter une string custom non listée dans EventType, pour
        extensibilité sans casser les déploiements en cours."""
        log_path = tmp_path / "audit.jsonl"
        with AuditLogger(log_path) as logger:
            logger.log("custom.event", session_id="s", payload={})
        evt = json.loads(log_path.read_text().strip())
        assert evt["event_type"] == "custom.event"

    def test_disabled_logger_is_silent(self, tmp_path: Path) -> None:
        log_path = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_path, enabled=False)
        logger.log(EventType.SYSTEM, payload={"x": 1})
        logger.close()
        assert not log_path.exists()

    def test_creates_parent_directory(self, tmp_path: Path) -> None:
        nested = tmp_path / "a" / "b" / "audit.jsonl"
        with AuditLogger(nested) as logger:
            logger.log(EventType.SYSTEM)
        assert nested.exists()


# ---------------------------------------------------------------------------
# Format des timestamps
# ---------------------------------------------------------------------------


class TestTimestampFormat:
    def test_ts_is_iso_utc_with_z(self, tmp_path: Path) -> None:
        log_path = tmp_path / "audit.jsonl"
        with AuditLogger(log_path) as logger:
            logger.log(EventType.SYSTEM)
        evt = json.loads(log_path.read_text().strip())
        ts = evt["ts"]
        # Format attendu : 2026-05-12T10:00:00.123456Z
        assert ts.endswith("Z")
        assert "T" in ts
        assert "." in ts  # microsecondes présentes

    def test_ts_is_sortable_lexicographically(self, tmp_path: Path) -> None:
        log_path = tmp_path / "audit.jsonl"
        with AuditLogger(log_path) as logger:
            for i in range(5):
                logger.log(EventType.SYSTEM, payload={"i": i})
        lines = log_path.read_text().splitlines()
        ts_list = [json.loads(l)["ts"] for l in lines]
        # Les ts doivent être croissants (l'écriture séquentielle l'assure)
        assert ts_list == sorted(ts_list)


# ---------------------------------------------------------------------------
# Persistance (fsync)
# ---------------------------------------------------------------------------


class TestPersistence:
    def test_data_persists_without_explicit_close(self, tmp_path: Path) -> None:
        """fsync à chaque write : pas besoin de close pour relire."""
        log_path = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_path)
        logger.log(EventType.SYSTEM, payload={"msg": "no-close"})
        # Pas de close() — on lit quand même
        content = log_path.read_text()
        assert "no-close" in content
        logger.close()


# ---------------------------------------------------------------------------
# Rotation
# ---------------------------------------------------------------------------


class TestRotation:
    def test_rotates_when_size_exceeded(self, tmp_path: Path) -> None:
        log_path = tmp_path / "audit.jsonl"
        # Rotation à ~1 KB pour test rapide
        logger = AuditLogger(log_path, rotation_size_mb=1)
        # On force la rotation en mettant rotation_size_bytes très petit
        logger.rotation_size_bytes = 200
        try:
            for i in range(20):
                logger.log(EventType.SYSTEM, payload={"i": i, "filler": "x" * 50})
        finally:
            logger.close()

        # Le fichier actuel existe + au moins un fichier roté
        assert log_path.exists()
        siblings = list(tmp_path.iterdir())
        rotated = [p for p in siblings if p.name.startswith("audit.jsonl.")]
        assert len(rotated) >= 1, f"Pas de fichier roté trouvé : {siblings}"

    def test_rotated_file_keeps_events(self, tmp_path: Path) -> None:
        log_path = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_path, rotation_size_mb=1)
        logger.rotation_size_bytes = 200
        try:
            for i in range(20):
                logger.log(EventType.SYSTEM, payload={"i": i, "filler": "x" * 50})
        finally:
            logger.close()

        # Concatène toutes les lignes de tous les fichiers
        all_events = []
        for p in sorted(tmp_path.iterdir()):
            if p.name.startswith("audit.jsonl"):
                all_events.extend(read_audit_log(p))
        # 20 événements écrits, 20 retrouvés (aucun perdu pendant la rotation)
        assert sum(1 for e in all_events if "i" in e.get("payload", {})) == 20


# ---------------------------------------------------------------------------
# Lecture
# ---------------------------------------------------------------------------


class TestReading:
    def test_read_audit_log_iterates_events(self, tmp_path: Path) -> None:
        log_path = tmp_path / "audit.jsonl"
        with AuditLogger(log_path) as logger:
            logger.log(EventType.SYSTEM, payload={"i": 1})
            logger.log(EventType.SYSTEM, payload={"i": 2})
        events = list(read_audit_log(log_path))
        assert len(events) == 2
        assert events[0]["payload"]["i"] == 1
        assert events[1]["payload"]["i"] == 2

    def test_read_missing_file_returns_empty(self, tmp_path: Path) -> None:
        assert list(read_audit_log(tmp_path / "missing.jsonl")) == []

    def test_malformed_line_is_reported_not_raised(self, tmp_path: Path) -> None:
        """Une ligne corrompue (crash en plein write par ex) ne doit pas
        empêcher de lire les lignes valides qui l'entourent.
        """
        log_path = tmp_path / "audit.jsonl"
        log_path.write_text(
            '{"event_type":"ok","ts":"x","session_id":null,"payload":{}}\n'
            "{this is broken json\n"
            '{"event_type":"ok2","ts":"y","session_id":null,"payload":{}}\n',
            encoding="utf-8",
        )
        events = list(read_audit_log(log_path))
        assert len(events) == 3
        assert events[0]["event_type"] == "ok"
        assert events[1]["event_type"] == "audit.malformed"
        assert events[2]["event_type"] == "ok2"


# ---------------------------------------------------------------------------
# Erreurs
# ---------------------------------------------------------------------------


class TestErrors:
    def test_logging_after_close_raises(self, tmp_path: Path) -> None:
        log_path = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_path)
        logger.close()
        with pytest.raises(AuditError):
            logger.log(EventType.SYSTEM)

    def test_close_is_idempotent(self, tmp_path: Path) -> None:
        log_path = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_path)
        logger.close()
        logger.close()  # ne doit pas lever


# ---------------------------------------------------------------------------
# Thread-safety
# ---------------------------------------------------------------------------


class TestThreadSafety:
    def test_concurrent_writes_dont_corrupt(self, tmp_path: Path) -> None:
        """100 threads × 50 events. On vérifie que chaque ligne reste un
        JSON valide (pas d'entrelacement de bytes) et qu'on retrouve les
        5000 événements.
        """
        log_path = tmp_path / "audit.jsonl"
        n_threads = 100
        events_per_thread = 50

        def worker(tid: int, logger: AuditLogger) -> None:
            for i in range(events_per_thread):
                logger.log(
                    EventType.SYSTEM,
                    session_id=f"t{tid}",
                    payload={"tid": tid, "i": i},
                )

        with AuditLogger(log_path) as logger:
            threads = [
                threading.Thread(target=worker, args=(t, logger))
                for t in range(n_threads)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        lines = log_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == n_threads * events_per_thread
        # Chaque ligne doit être un JSON parsable (pas d'entrelacement)
        for line in lines:
            evt = json.loads(line)  # lève si corrompu
            assert "ts" in evt
