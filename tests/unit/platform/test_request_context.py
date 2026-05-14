"""Tests du filtrage des scopes par RequestContext."""

from __future__ import annotations

import pytest

from jarvis.platform.permissions import (
    Decision,
    PermissionChecker,
    PermissionPolicy,
    RequestContext,
    create_default_session,
)


@pytest.fixture
def policy() -> PermissionPolicy:
    return PermissionPolicy.model_validate(
        {
            "scopes": {
                "fs.read": {"dangerous": False},
                "fs.write": {"dangerous": True},
                "desktop.control": {"dangerous": True},
                "shell.exec": {"dangerous": True},
            },
            "roles": {
                "default": {
                    "scopes": [
                        "fs.read",
                        "fs.write",
                        "desktop.control",
                        "shell.exec",
                    ]
                },
            },
            "default_session": {"role": "default"},
            "remote_blocked_scopes": ["desktop.control", "shell.exec"],
        }
    )


@pytest.fixture
def session(policy):
    return create_default_session(policy, session_id="test")


@pytest.fixture
def checker(policy):
    return PermissionChecker(policy)


class TestLocalContext:
    def test_local_allows_blocked_scopes(self, checker, session) -> None:
        """En contexte LOCAL, les scopes 'remote-bloqués' restent accessibles
        (juste avec confirmation s'ils sont dangereux)."""
        result = checker.check(
            session,
            ["desktop.control"],
            context=RequestContext.LOCAL,
        )
        assert result.decision is Decision.ALLOW_WITH_CONFIRMATION

    def test_default_context_is_local(self, checker, session) -> None:
        """Sans context explicite, on est en LOCAL (rétro-compat)."""
        result = checker.check(session, ["desktop.control"])
        assert result.decision is Decision.ALLOW_WITH_CONFIRMATION


class TestRemoteContext:
    def test_remote_denies_blocked_scopes(self, checker, session) -> None:
        result = checker.check(
            session,
            ["desktop.control"],
            context=RequestContext.REMOTE,
        )
        assert result.decision is Decision.DENY
        assert "desktop.control" in result.missing_scopes
        assert "remote" in result.reason.lower()

    def test_remote_allows_unblocked_scopes(self, checker, session) -> None:
        """Les scopes hors blocklist passent normalement en remote."""
        result = checker.check(
            session,
            ["fs.read"],
            context=RequestContext.REMOTE,
        )
        assert result.decision is Decision.ALLOW

    def test_remote_blocks_first_then_missing(
        self, checker, session
    ) -> None:
        """Si on demande blocked + missing, l'erreur 'blocked' a priorité."""
        result = checker.check(
            session,
            ["desktop.control", "unknown.scope"],
            context=RequestContext.REMOTE,
        )
        assert result.decision is Decision.DENY
        # On veut savoir précisément ce qui est bloqué côté remote
        assert "desktop.control" in result.missing_scopes


class TestPolicyDefault:
    def test_no_remote_blocked_scopes_means_open(self) -> None:
        policy = PermissionPolicy.model_validate(
            {
                "scopes": {"fs.read": {"dangerous": False}},
                "roles": {"default": {"scopes": ["fs.read"]}},
                "default_session": {"role": "default"},
                # remote_blocked_scopes absent → []
            }
        )
        checker = PermissionChecker(policy)
        session = create_default_session(policy, "x")
        result = checker.check(
            session, ["fs.read"], context=RequestContext.REMOTE
        )
        assert result.decision is Decision.ALLOW
