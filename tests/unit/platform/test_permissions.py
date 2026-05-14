"""Tests du système de permissions.

C'est le module le plus critique pour la sécurité — on teste exhaustivement
les cas allow/deny/confirmation et l'expiration des élévations.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.platform.errors import ConfigError, PermissionDenied
from jarvis.platform.permissions import (
    CheckResult,
    Decision,
    Elevation,
    PermissionChecker,
    PermissionPolicy,
    Scopes,
    Session,
    create_default_session,
    grant_elevation,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def policy() -> PermissionPolicy:
    """Policy de référence utilisée par la plupart des tests."""
    return PermissionPolicy.model_validate(
        {
            "scopes": {
                "fs.read": {"description": "lecture", "dangerous": False},
                "fs.write": {"description": "écriture", "dangerous": True},
                "shell.exec": {"description": "shell", "dangerous": True},
                "memory.read": {"description": "mem read", "dangerous": False},
            },
            "roles": {
                "reader": {"scopes": ["fs.read", "memory.read"]},
                "default": {"scopes": ["fs.read", "fs.write", "memory.read"]},
                "power": {"scopes": ["fs.read", "fs.write", "shell.exec", "memory.read"]},
            },
            "default_session": {"role": "default", "max_elevation_duration_s": 600},
        }
    )


@pytest.fixture
def reader_session(policy: PermissionPolicy) -> Session:
    return Session(
        session_id="s1",
        role="reader",
        base_scopes=policy.scopes_of_role("reader"),
    )


@pytest.fixture
def default_session(policy: PermissionPolicy) -> Session:
    return create_default_session(policy, session_id="s2")


@pytest.fixture
def checker(policy: PermissionPolicy) -> PermissionChecker:
    return PermissionChecker(policy)


# ---------------------------------------------------------------------------
# Chargement de la policy
# ---------------------------------------------------------------------------


class TestPolicyLoading:
    def test_load_from_yaml(self, tmp_path: Path) -> None:
        p = tmp_path / "perm.yaml"
        p.write_text(
            """
scopes:
  fs.read:
    description: ok
    dangerous: false
roles:
  reader:
    scopes: [fs.read]
default_session:
  role: reader
""",
            encoding="utf-8",
        )
        loaded = PermissionPolicy.load(p)
        assert "fs.read" in loaded.scopes
        assert loaded.scopes_of_role("reader") == frozenset({"fs.read"})

    def test_load_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError):
            PermissionPolicy.load(tmp_path / "nope.yaml")

    def test_load_invalid_yaml(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text("scopes: [\n", encoding="utf-8")
        with pytest.raises(ConfigError):
            PermissionPolicy.load(p)

    def test_role_referencing_unknown_scope_rejected(self) -> None:
        with pytest.raises(Exception):  # pydantic ValidationError
            PermissionPolicy.model_validate(
                {
                    "scopes": {"fs.read": {}},
                    "roles": {"bad": {"scopes": ["fs.read", "made.up"]}},
                }
            )


# ---------------------------------------------------------------------------
# Décision : allow / deny / confirmation
# ---------------------------------------------------------------------------


class TestCheckerDecisions:
    def test_no_scopes_required_allows(
        self, checker: PermissionChecker, reader_session: Session
    ) -> None:
        result = checker.check(reader_session, [])
        assert result.decision is Decision.ALLOW
        assert result.is_allowed

    def test_safe_scope_granted_allows(
        self, checker: PermissionChecker, reader_session: Session
    ) -> None:
        result = checker.check(reader_session, [Scopes.FS_READ])
        assert result.decision is Decision.ALLOW
        assert result.missing_scopes == ()

    def test_missing_scope_denies(
        self, checker: PermissionChecker, reader_session: Session
    ) -> None:
        result = checker.check(reader_session, [Scopes.FS_WRITE])
        assert result.decision is Decision.DENY
        assert "fs.write" in result.missing_scopes
        assert not result.is_allowed

    def test_multiple_missing_scopes_all_listed(
        self, checker: PermissionChecker, reader_session: Session
    ) -> None:
        result = checker.check(
            reader_session, [Scopes.FS_WRITE, Scopes.SHELL_EXEC]
        )
        assert result.decision is Decision.DENY
        assert set(result.missing_scopes) == {"fs.write", "shell.exec"}

    def test_dangerous_scope_returns_confirmation(
        self, checker: PermissionChecker, default_session: Session
    ) -> None:
        # default a fs.write, qui est marqué dangerous
        result = checker.check(default_session, [Scopes.FS_WRITE])
        assert result.decision is Decision.ALLOW_WITH_CONFIRMATION
        assert result.is_allowed

    def test_mix_safe_and_dangerous_returns_confirmation(
        self, checker: PermissionChecker, default_session: Session
    ) -> None:
        result = checker.check(
            default_session, [Scopes.FS_READ, Scopes.FS_WRITE]
        )
        assert result.decision is Decision.ALLOW_WITH_CONFIRMATION


# ---------------------------------------------------------------------------
# Mode strict (assert_allowed) — lève PermissionDenied
# ---------------------------------------------------------------------------


class TestAssertAllowed:
    def test_allowed_returns_result(
        self, checker: PermissionChecker, reader_session: Session
    ) -> None:
        r = checker.assert_allowed(reader_session, [Scopes.FS_READ])
        assert r.decision is Decision.ALLOW

    def test_denied_raises_permission_denied(
        self, checker: PermissionChecker, reader_session: Session
    ) -> None:
        with pytest.raises(PermissionDenied) as exc:
            checker.assert_allowed(
                reader_session, [Scopes.SHELL_EXEC], action_name="run_shell"
            )
        assert exc.value.context["action"] == "run_shell"
        assert "shell.exec" in exc.value.context["missing"]
        assert exc.value.context["session_id"] == "s1"

    def test_confirmation_does_not_raise(
        self, checker: PermissionChecker, default_session: Session
    ) -> None:
        """En mode strict, ALLOW_WITH_CONFIRMATION ne lève pas — c'est à
        l'orchestrateur d'avoir géré la confirmation en amont.
        """
        r = checker.assert_allowed(default_session, [Scopes.FS_WRITE])
        assert r.decision is Decision.ALLOW_WITH_CONFIRMATION


# ---------------------------------------------------------------------------
# Élévations temporaires
# ---------------------------------------------------------------------------


class TestElevations:
    def test_grant_elevation_adds_scope(
        self,
        policy: PermissionPolicy,
        reader_session: Session,
        checker: PermissionChecker,
    ) -> None:
        assert not reader_session.has_scope(Scopes.SHELL_EXEC)
        grant_elevation(policy, reader_session, [Scopes.SHELL_EXEC], duration_s=60)
        assert reader_session.has_scope(Scopes.SHELL_EXEC)
        # Et le checker doit la voir
        r = checker.check(reader_session, [Scopes.SHELL_EXEC])
        assert r.is_allowed

    def test_expired_elevation_is_ignored(
        self, policy: PermissionPolicy, reader_session: Session
    ) -> None:
        # Élévation accordée à t=1000, expire à 1010
        grant_elevation(
            policy, reader_session, [Scopes.SHELL_EXEC], duration_s=10, now=1000.0
        )
        assert reader_session.has_scope(Scopes.SHELL_EXEC, now=1005.0)
        assert not reader_session.has_scope(Scopes.SHELL_EXEC, now=1011.0)

    def test_elevation_exceeding_max_duration_rejected(
        self, policy: PermissionPolicy, reader_session: Session
    ) -> None:
        # max = 600s dans la fixture
        with pytest.raises(PermissionDenied) as exc:
            grant_elevation(
                policy, reader_session, [Scopes.SHELL_EXEC], duration_s=10_000
            )
        assert exc.value.context["max_s"] == 600

    def test_zero_duration_rejected(
        self, policy: PermissionPolicy, reader_session: Session
    ) -> None:
        with pytest.raises(PermissionDenied):
            grant_elevation(
                policy, reader_session, [Scopes.SHELL_EXEC], duration_s=0
            )

    def test_elevation_with_unknown_scope_rejected(
        self, policy: PermissionPolicy, reader_session: Session
    ) -> None:
        with pytest.raises(PermissionDenied) as exc:
            grant_elevation(
                policy, reader_session, ["totally.fake"], duration_s=60
            )
        assert "totally.fake" in exc.value.context["unknown"]

    def test_multiple_elevations_compose(
        self, policy: PermissionPolicy, reader_session: Session
    ) -> None:
        grant_elevation(policy, reader_session, [Scopes.SHELL_EXEC], duration_s=60)
        grant_elevation(policy, reader_session, [Scopes.FS_WRITE], duration_s=60)
        assert reader_session.has_scope(Scopes.SHELL_EXEC)
        assert reader_session.has_scope(Scopes.FS_WRITE)


# ---------------------------------------------------------------------------
# Cas de bord — sécurité
# ---------------------------------------------------------------------------


class TestSecurityEdgeCases:
    """Cas où un bug pourrait élargir silencieusement les permissions."""

    def test_active_scopes_returns_immutable(self, reader_session: Session) -> None:
        scopes = reader_session.active_scopes()
        # frozenset ne peut pas être muté
        with pytest.raises(AttributeError):
            scopes.add("evil.scope")  # type: ignore[attr-defined]

    def test_empty_role_grants_nothing(self) -> None:
        policy = PermissionPolicy.model_validate(
            {
                "scopes": {"fs.read": {}},
                "roles": {"empty": {"scopes": []}},
                "default_session": {"role": "empty"},
            }
        )
        sess = create_default_session(policy, "x")
        checker = PermissionChecker(policy)
        assert not checker.check(sess, [Scopes.FS_READ]).is_allowed

    def test_unknown_role_raises_on_session_creation(
        self, policy: PermissionPolicy
    ) -> None:
        with pytest.raises(ConfigError):
            Session(
                session_id="x",
                role="ghost",
                base_scopes=policy.scopes_of_role("ghost"),  # lève ici
            )

    def test_dangerous_flag_default_is_safe(self) -> None:
        """Un scope sans flag explicite est considéré non dangereux —
        mais l'utilisateur doit déclarer explicitement les dangereux.
        """
        policy = PermissionPolicy.model_validate(
            {"scopes": {"new.scope": {"description": "x"}}, "roles": {}}
        )
        assert policy.is_dangerous("new.scope") is False

    def test_check_with_now_parameter_for_determinism(
        self, policy: PermissionPolicy, reader_session: Session
    ) -> None:
        """Le checker doit accepter un ``now`` injecté pour tests déterministes."""
        grant_elevation(
            policy, reader_session, [Scopes.FS_WRITE], duration_s=100, now=1000.0
        )
        checker = PermissionChecker(policy)
        # Élévation active à t=1050
        r1 = checker.check(reader_session, [Scopes.FS_WRITE], now=1050.0)
        assert r1.is_allowed
        # Expirée à t=2000
        r2 = checker.check(reader_session, [Scopes.FS_WRITE], now=2000.0)
        assert r2.decision is Decision.DENY


# ---------------------------------------------------------------------------
# Sérialisation du CheckResult (pour audit)
# ---------------------------------------------------------------------------


class TestCheckResult:
    def test_is_allowed_for_allow(self) -> None:
        assert CheckResult(Decision.ALLOW).is_allowed

    def test_is_allowed_for_confirmation(self) -> None:
        assert CheckResult(Decision.ALLOW_WITH_CONFIRMATION).is_allowed

    def test_is_not_allowed_for_deny(self) -> None:
        assert not CheckResult(Decision.DENY).is_allowed
