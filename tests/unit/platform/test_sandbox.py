"""Tests du sandbox subprocess."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from jarvis.platform.errors import SandboxError
from jarvis.platform.sandbox import Sandbox, SandboxResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sandbox(tmp_path: Path) -> Sandbox:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return Sandbox(workspace=workspace, default_timeout_s=10)


# ---------------------------------------------------------------------------
# Exécution nominale
# ---------------------------------------------------------------------------


class TestNominalExecution:
    def test_runs_simple_command(self, sandbox: Sandbox) -> None:
        result = sandbox.run([sys.executable, "-c", "print('hello')"])
        assert result.succeeded
        assert "hello" in result.stdout
        assert result.returncode == 0
        assert not result.timed_out

    def test_captures_stderr(self, sandbox: Sandbox) -> None:
        result = sandbox.run(
            [sys.executable, "-c", "import sys; sys.stderr.write('boom')"]
        )
        assert "boom" in result.stderr

    def test_returns_nonzero_exit(self, sandbox: Sandbox) -> None:
        result = sandbox.run([sys.executable, "-c", "import sys; sys.exit(42)"])
        assert result.returncode == 42
        assert not result.succeeded

    def test_stdin_is_passed(self, sandbox: Sandbox) -> None:
        result = sandbox.run(
            [sys.executable, "-c", "import sys; print(sys.stdin.read().upper())"],
            stdin="hello world",
        )
        assert "HELLO WORLD" in result.stdout

    def test_default_cwd_is_workspace(self, sandbox: Sandbox) -> None:
        result = sandbox.run([sys.executable, "-c", "import os; print(os.getcwd())"])
        assert str(sandbox.workspace) in result.stdout


# ---------------------------------------------------------------------------
# Contrainte cwd
# ---------------------------------------------------------------------------


class TestCwdConstraint:
    def test_cwd_inside_workspace_allowed(
        self, sandbox: Sandbox, tmp_path: Path
    ) -> None:
        sub = sandbox.workspace / "sub"
        sub.mkdir()
        result = sandbox.run(
            [sys.executable, "-c", "import os; print(os.getcwd())"], cwd=sub
        )
        assert str(sub) in result.stdout

    def test_cwd_outside_workspace_rejected(self, sandbox: Sandbox) -> None:
        with pytest.raises(SandboxError) as exc:
            sandbox.run([sys.executable, "-c", "pass"], cwd="/tmp")
        assert "hors du workspace" in exc.value.message

    def test_cwd_traversal_rejected(
        self, sandbox: Sandbox, tmp_path: Path
    ) -> None:
        traversal = sandbox.workspace / ".." / ".."
        with pytest.raises(SandboxError):
            sandbox.run([sys.executable, "-c", "pass"], cwd=traversal)

    def test_allow_outside_workspace_bypass(
        self, sandbox: Sandbox, tmp_path: Path
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        result = sandbox.run(
            [sys.executable, "-c", "import os; print(os.getcwd())"],
            cwd=outside,
            allow_outside_workspace=True,
        )
        assert str(outside) in result.stdout

    def test_nonexistent_cwd_rejected(self, sandbox: Sandbox) -> None:
        with pytest.raises(SandboxError):
            sandbox.run(
                [sys.executable, "-c", "pass"],
                cwd=sandbox.workspace / "no" / "such" / "dir",
            )


# ---------------------------------------------------------------------------
# Timeout & kill
# ---------------------------------------------------------------------------


class TestTimeout:
    def test_timeout_kills_process(self, sandbox: Sandbox) -> None:
        result = sandbox.run(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            timeout_s=1,
        )
        assert result.timed_out
        assert not result.succeeded
        assert result.returncode == -1
        assert any("timeout" in n for n in result.notes)
        # Doit avoir terminé en ~1s, pas 10s
        assert result.duration_s < 3.0

    def test_short_running_under_timeout_succeeds(self, sandbox: Sandbox) -> None:
        result = sandbox.run([sys.executable, "-c", "print('quick')"], timeout_s=5)
        assert not result.timed_out
        assert result.succeeded


# ---------------------------------------------------------------------------
# Validation de la commande
# ---------------------------------------------------------------------------


class TestCommandValidation:
    def test_empty_command_rejected(self, sandbox: Sandbox) -> None:
        with pytest.raises(SandboxError) as exc:
            sandbox.run([])
        assert "vide" in exc.value.message.lower()

    def test_nonexistent_executable_rejected(self, sandbox: Sandbox) -> None:
        with pytest.raises(SandboxError) as exc:
            sandbox.run(["__definitely_not_a_real_binary_xyz__"])
        assert "introuvable" in exc.value.message.lower()

    def test_absolute_path_nonexistent_rejected(self, sandbox: Sandbox) -> None:
        with pytest.raises(SandboxError):
            sandbox.run(["/nonexistent/binary/xyz"])

    def test_non_string_argument_rejected(self, sandbox: Sandbox) -> None:
        with pytest.raises(SandboxError) as exc:
            sandbox.run([sys.executable, 42])  # type: ignore[list-item]
        assert "string" in exc.value.message.lower()


# ---------------------------------------------------------------------------
# Environnement
# ---------------------------------------------------------------------------


class TestEnvironment:
    def test_path_is_set(self, sandbox: Sandbox) -> None:
        """PATH minimal doit toujours être présent, sinon les binaires
        relatifs ne se résoudraient pas dans le process."""
        result = sandbox.run(
            [sys.executable, "-c", "import os; print(os.environ.get('PATH', '<none>'))"]
        )
        assert "<none>" not in result.stdout
        assert ":" in result.stdout or "/" in result.stdout

    def test_custom_env_is_passed(self, sandbox: Sandbox) -> None:
        result = sandbox.run(
            [sys.executable, "-c", "import os; print(os.environ.get('FOO', ''))"],
            env={"FOO": "bar"},
        )
        assert "bar" in result.stdout

    def test_default_env_is_minimal(self, sandbox: Sandbox) -> None:
        """Une variable non listée dans _MIN_ENV_KEYS et non passée
        explicitement ne doit PAS fuiter dans le sandbox."""
        import os as os_

        os_.environ["JARVIS_TEST_LEAK_VAR"] = "secret"
        try:
            result = sandbox.run(
                [
                    sys.executable,
                    "-c",
                    "import os; print(os.environ.get('JARVIS_TEST_LEAK_VAR', '<none>'))",
                ]
            )
            assert "<none>" in result.stdout
            assert "secret" not in result.stdout
        finally:
            os_.environ.pop("JARVIS_TEST_LEAK_VAR", None)


# ---------------------------------------------------------------------------
# Sérialisation pour audit
# ---------------------------------------------------------------------------


class TestResultSerialization:
    def test_to_dict_has_stable_keys(self, sandbox: Sandbox) -> None:
        result = sandbox.run([sys.executable, "-c", "print('x')"])
        d = result.to_dict()
        assert set(d.keys()) == {
            "cmd",
            "returncode",
            "stdout_len",
            "stderr_len",
            "duration_s",
            "timed_out",
            "cwd",
            "notes",
        }

    def test_to_dict_doesnt_leak_full_stdout(self, sandbox: Sandbox) -> None:
        """L'audit ne doit pas balancer tout le stdout (potentiellement
        énorme ou sensible) — seulement sa longueur."""
        result = sandbox.run(
            [sys.executable, "-c", "print('A' * 100000)"]
        )
        d = result.to_dict()
        assert "stdout" not in d
        assert d["stdout_len"] >= 100000

    def test_result_is_immutable(self, sandbox: Sandbox) -> None:
        result = sandbox.run([sys.executable, "-c", "pass"])
        with pytest.raises(Exception):  # frozen dataclass
            result.returncode = 999  # type: ignore[misc]
