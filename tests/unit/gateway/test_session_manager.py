"""Tests du SessionManager."""

from __future__ import annotations

import time

import pytest

from jarvis.gateway.session_manager import (
    ResumeTokenExpired,
    SessionManager,
    SessionNotFound,
)
from jarvis.platform.permissions import PermissionPolicy


@pytest.fixture
def policy() -> PermissionPolicy:
    return PermissionPolicy.model_validate(
        {
            "scopes": {"fs.read": {"dangerous": False}},
            "roles": {"default": {"scopes": ["fs.read"]}},
            "default_session": {"role": "default"},
        }
    )


class TestSessions:
    def test_get_or_create_new(self, policy) -> None:
        mgr = SessionManager(policy)
        s = mgr.get_or_create()
        assert s.session_id.startswith("sess_")
        assert "fs.read" in s.active_scopes()

    def test_get_or_create_existing_returns_same(self, policy) -> None:
        mgr = SessionManager(policy)
        s1 = mgr.get_or_create("my-id")
        s2 = mgr.get_or_create("my-id")
        assert s1 is s2

    def test_get_unknown_raises(self, policy) -> None:
        mgr = SessionManager(policy)
        with pytest.raises(SessionNotFound):
            mgr.get("ghost")


class TestResumeTokens:
    def test_store_and_pop(self, policy) -> None:
        mgr = SessionManager(policy)
        sess = mgr.get_or_create("s1")
        token = mgr.store_pending(sess.session_id, {"intent": "x"})
        assert token.startswith("rt_")
        pending = mgr.pop_pending(token)
        assert pending.session_id == "s1"
        assert pending.state["intent"] == "x"

    def test_pop_one_shot(self, policy) -> None:
        mgr = SessionManager(policy)
        token = mgr.store_pending("s1", {"intent": "x"})
        mgr.pop_pending(token)
        with pytest.raises(ResumeTokenExpired):
            mgr.pop_pending(token)

    def test_unknown_token(self, policy) -> None:
        mgr = SessionManager(policy)
        with pytest.raises(ResumeTokenExpired):
            mgr.pop_pending("rt_ghost")

    def test_expired_token_rejected(self, policy) -> None:
        mgr = SessionManager(policy, resume_ttl_s=0.05)
        token = mgr.store_pending("s1", {"intent": "x"})
        time.sleep(0.1)
        with pytest.raises(ResumeTokenExpired):
            mgr.pop_pending(token)

    def test_has_pending_for(self, policy) -> None:
        mgr = SessionManager(policy)
        mgr.store_pending("s1", {"x": 1})
        assert mgr.has_pending_for("s1")
        assert not mgr.has_pending_for("s2")

    def test_cleanup_expired(self, policy) -> None:
        mgr = SessionManager(policy, resume_ttl_s=0.05)
        mgr.store_pending("s1", {})
        mgr.store_pending("s2", {})
        time.sleep(0.1)
        n = mgr.cleanup_expired()
        assert n == 2
        assert mgr.pending_count() == 0
