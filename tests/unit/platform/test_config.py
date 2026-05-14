"""Tests du module config."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from jarvis.platform.config import (
    AuditConfig,
    OrchestratorConfig,
    Settings,
    SystemConfig,
)
from jarvis.platform.errors import ConfigError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def minimal_yaml(tmp_path: Path) -> Path:
    """Un fichier YAML minimal valide."""
    p = tmp_path / "minimal.yaml"
    p.write_text("system:\n  name: test\n", encoding="utf-8")
    return p


@pytest.fixture
def full_yaml(tmp_path: Path) -> Path:
    """Un YAML complet — proche du default.yaml de prod."""
    content = """
system:
  name: jarvis-test
  workspace: {ws}
  data_dir: {dd}
  log_level: DEBUG

audit:
  enabled: true
  path: audit/actions.jsonl
  rotation_size_mb: 50

orchestrator:
  max_iterations: 10
  cycle_timeout_s: 120

sandbox:
  shell_timeout_s: 15
  max_memory_mb: 512
""".format(ws=tmp_path / "ws", dd=tmp_path / "data")
    p = tmp_path / "full.yaml"
    p.write_text(content, encoding="utf-8")
    return p


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nettoie toute variable JARVIS__ qui pourrait polluer les tests."""
    for k in list(os.environ):
        if k.startswith("JARVIS"):
            monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------------------
# Chargement nominal
# ---------------------------------------------------------------------------


class TestLoading:
    def test_loads_minimal_yaml(self, minimal_yaml: Path) -> None:
        s = Settings.load(minimal_yaml)
        assert s.system.name == "test"
        # Les autres sections prennent leurs valeurs par défaut
        assert s.orchestrator.max_iterations == 5

    def test_loads_full_yaml(self, full_yaml: Path) -> None:
        s = Settings.load(full_yaml)
        assert s.system.name == "jarvis-test"
        assert s.system.log_level == "DEBUG"
        assert s.audit.rotation_size_mb == 50
        assert s.orchestrator.max_iterations == 10
        assert s.sandbox.shell_timeout_s == 15

    def test_empty_yaml_uses_defaults(self, tmp_path: Path) -> None:
        p = tmp_path / "empty.yaml"
        p.write_text("", encoding="utf-8")
        s = Settings.load(p)
        assert s.system.name == "jarvis"  # défaut

    def test_load_respects_env_var_for_path(
        self,
        minimal_yaml: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("JARVIS_CONFIG_FILE", str(minimal_yaml))
        s = Settings.load()  # pas d'argument
        assert s.system.name == "test"


# ---------------------------------------------------------------------------
# Erreurs de chargement
# ---------------------------------------------------------------------------


class TestLoadingErrors:
    def test_missing_file_raises_config_error(self, tmp_path: Path) -> None:
        missing = tmp_path / "nope.yaml"
        with pytest.raises(ConfigError) as exc_info:
            Settings.load(missing)
        assert "introuvable" in exc_info.value.message.lower()
        assert exc_info.value.context["path"] == str(missing)

    def test_invalid_yaml_raises_config_error(self, tmp_path: Path) -> None:
        p = tmp_path / "broken.yaml"
        p.write_text("system:\n  name: [unclosed\n", encoding="utf-8")
        with pytest.raises(ConfigError) as exc_info:
            Settings.load(p)
        assert "yaml" in exc_info.value.message.lower()

    def test_yaml_not_a_mapping_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "list.yaml"
        p.write_text("- foo\n- bar\n", encoding="utf-8")
        with pytest.raises(ConfigError) as exc_info:
            Settings.load(p)
        assert "mapping" in exc_info.value.message.lower()

    def test_unknown_key_is_rejected(self, tmp_path: Path) -> None:
        """``extra=forbid`` doit détecter les typos."""
        p = tmp_path / "typo.yaml"
        p.write_text("sytsem:\n  name: test\n", encoding="utf-8")  # typo volontaire
        with pytest.raises(ConfigError):
            Settings.load(p)

    def test_invalid_log_level_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text("system:\n  log_level: VERBOSE\n", encoding="utf-8")
        with pytest.raises(ConfigError):
            Settings.load(p)

    def test_negative_iteration_count_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text("orchestrator:\n  max_iterations: -1\n", encoding="utf-8")
        with pytest.raises(ConfigError):
            Settings.load(p)


# ---------------------------------------------------------------------------
# Expansion des chemins
# ---------------------------------------------------------------------------


class TestPathExpansion:
    def test_tilde_is_expanded(self, tmp_path: Path) -> None:
        p = tmp_path / "tilde.yaml"
        p.write_text("system:\n  workspace: ~/jarvis_ws\n", encoding="utf-8")
        s = Settings.load(p)
        # Le ~ doit être expansé
        assert "~" not in str(s.system.workspace)
        assert s.system.workspace.is_absolute()

    def test_envvar_in_path_is_expanded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MY_BASE", str(tmp_path))
        p = tmp_path / "env.yaml"
        p.write_text("system:\n  workspace: $MY_BASE/work\n", encoding="utf-8")
        s = Settings.load(p)
        assert str(tmp_path) in str(s.system.workspace)


# ---------------------------------------------------------------------------
# Override par variables d'environnement
# ---------------------------------------------------------------------------


class TestEnvOverrides:
    def test_env_overrides_yaml(
        self, full_yaml: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("JARVIS__ORCHESTRATOR__MAX_ITERATIONS", "42")
        s = Settings.load(full_yaml)
        assert s.orchestrator.max_iterations == 42  # env > yaml

    def test_env_nested_override(
        self, full_yaml: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("JARVIS__SYSTEM__LOG_LEVEL", "warning")
        s = Settings.load(full_yaml)
        assert s.system.log_level == "WARNING"  # validation + upper


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class TestAuditConfigPath:
    def test_relative_path_resolved_under_data_dir(self) -> None:
        ac = AuditConfig(path="audit/x.jsonl")
        resolved = ac.resolved_path(Path("/data/jarvis"))
        assert resolved == Path("/data/jarvis/audit/x.jsonl")

    def test_absolute_path_kept_as_is(self) -> None:
        ac = AuditConfig(path="/var/log/jarvis.jsonl")
        resolved = ac.resolved_path(Path("/data/jarvis"))
        assert resolved == Path("/var/log/jarvis.jsonl")


class TestEnsureDirectories:
    def test_creates_workspace_and_data_dir(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        dd = tmp_path / "data"
        p = tmp_path / "cfg.yaml"
        p.write_text(
            f"system:\n  workspace: {ws}\n  data_dir: {dd}\n", encoding="utf-8"
        )
        s = Settings.load(p)
        assert not ws.exists()
        assert not dd.exists()
        s.ensure_directories()
        assert ws.is_dir()
        assert dd.is_dir()

    def test_creates_audit_parent_directory(self, tmp_path: Path) -> None:
        p = tmp_path / "cfg.yaml"
        p.write_text(
            f"system:\n  data_dir: {tmp_path / 'd'}\n"
            f"audit:\n  enabled: true\n  path: deep/nested/log.jsonl\n",
            encoding="utf-8",
        )
        s = Settings.load(p)
        s.ensure_directories()
        assert (tmp_path / "d" / "deep" / "nested").is_dir()

    def test_idempotent(self, tmp_path: Path) -> None:
        p = tmp_path / "cfg.yaml"
        p.write_text(
            f"system:\n  workspace: {tmp_path / 'ws'}\n"
            f"  data_dir: {tmp_path / 'data'}\n",
            encoding="utf-8",
        )
        s = Settings.load(p)
        s.ensure_directories()
        s.ensure_directories()  # second call must not raise


# ---------------------------------------------------------------------------
# Sous-modèles isolés
# ---------------------------------------------------------------------------


class TestSubModels:
    def test_system_config_defaults(self) -> None:
        sc = SystemConfig()
        assert sc.name == "jarvis"
        assert sc.log_level == "INFO"
        assert sc.workspace.is_absolute()

    def test_orchestrator_bounds(self) -> None:
        with pytest.raises(Exception):  # pydantic ValidationError
            OrchestratorConfig(max_iterations=100)  # > 50
        with pytest.raises(Exception):
            OrchestratorConfig(max_iterations=0)
