"""Tests du ToolRegistry."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.capabilities.tools.base import (
    Tool,
    ToolContext,
    ToolResult,
    tool,
)
from jarvis.capabilities.tools.registry import ToolRegistry
from jarvis.platform.audit import AuditLogger, read_audit_log
from jarvis.platform.errors import PermissionDenied, ToolExecutionError, ToolNotFound
from jarvis.platform.permissions import (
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
    return PermissionPolicy.model_validate(
        {
            "scopes": {
                "fs.read": {"dangerous": False},
                "fs.write": {"dangerous": True},
                "memory.read": {"dangerous": False},
            },
            "roles": {
                "reader": {"scopes": ["fs.read", "memory.read"]},
                "default": {"scopes": ["fs.read", "fs.write", "memory.read"]},
            },
            "default_session": {"role": "default"},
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
    return create_default_session(policy, "s2")


@pytest.fixture
def checker(policy: PermissionPolicy) -> PermissionChecker:
    return PermissionChecker(policy)


@pytest.fixture
def audit(tmp_path: Path) -> AuditLogger:
    return AuditLogger(tmp_path / "audit.jsonl")


@pytest.fixture
def sample_tools() -> list[Tool]:
    @tool(scopes=["fs.read"])
    def read_thing(path: str) -> ToolResult:
        """Lit une chose."""
        return ToolResult.ok(data=f"contenu de {path}")

    @tool(scopes=["fs.write"])
    def write_thing(path: str, content: str) -> ToolResult:
        """Écrit une chose (scope dangereux)."""
        return ToolResult.ok(data=f"écrit dans {path}", written=len(content))

    @tool()  # pas de scopes
    def pure_tool(x: int) -> ToolResult:
        """Tool pur sans permissions."""
        return ToolResult.ok(data=x * 2)

    return [read_thing, write_thing, pure_tool]


# ---------------------------------------------------------------------------
# Enregistrement
# ---------------------------------------------------------------------------


class TestRegistration:
    def test_register_and_get(self, sample_tools: list[Tool]) -> None:
        reg = ToolRegistry()
        reg.register(sample_tools[0])
        t = reg.get("read_thing")
        assert t.name == "read_thing"

    def test_register_many(self, sample_tools: list[Tool]) -> None:
        reg = ToolRegistry()
        reg.register_many(sample_tools)
        assert set(reg.list_names()) == {"read_thing", "write_thing", "pure_tool"}

    def test_duplicate_rejected(self, sample_tools: list[Tool]) -> None:
        reg = ToolRegistry()
        reg.register(sample_tools[0])
        with pytest.raises(ToolExecutionError):
            reg.register(sample_tools[0])

    def test_duplicate_replace_allowed(self, sample_tools: list[Tool]) -> None:
        reg = ToolRegistry()
        reg.register(sample_tools[0])
        reg.register(sample_tools[0], replace=True)  # ne lève pas

    def test_get_unknown_raises(self) -> None:
        reg = ToolRegistry()
        with pytest.raises(ToolNotFound):
            reg.get("nope")

    def test_unregister(self, sample_tools: list[Tool]) -> None:
        reg = ToolRegistry()
        reg.register(sample_tools[0])
        reg.unregister("read_thing")
        assert "read_thing" not in reg.list_names()


# ---------------------------------------------------------------------------
# Exposition au LLM
# ---------------------------------------------------------------------------


class TestLLMDefinitions:
    def test_all_tools_when_no_session(self, sample_tools: list[Tool]) -> None:
        reg = ToolRegistry()
        reg.register_many(sample_tools)
        defs = reg.llm_definitions()
        names = [d["name"] for d in defs]
        assert set(names) == {"read_thing", "write_thing", "pure_tool"}

    def test_filtered_by_session_scopes(
        self,
        sample_tools: list[Tool],
        reader_session: Session,
    ) -> None:
        """Le reader_session n'a pas fs.write, donc write_thing doit être
        caché du LLM."""
        reg = ToolRegistry()
        reg.register_many(sample_tools)
        defs = reg.llm_definitions(session=reader_session)
        names = {d["name"] for d in defs}
        assert "read_thing" in names
        assert "pure_tool" in names  # pas de scopes
        assert "write_thing" not in names


# ---------------------------------------------------------------------------
# Dispatch nominal
# ---------------------------------------------------------------------------


class TestExecute:
    async def test_simple_call_succeeds(
        self,
        sample_tools: list[Tool],
        checker: PermissionChecker,
        default_session: Session,
    ) -> None:
        reg = ToolRegistry(checker=checker)
        reg.register_many(sample_tools)
        r = await reg.execute(
            "read_thing", {"path": "/x"}, session=default_session
        )
        assert r.success
        assert "contenu de /x" in r.data

    async def test_unknown_tool_raises(
        self,
        checker: PermissionChecker,
        default_session: Session,
    ) -> None:
        reg = ToolRegistry(checker=checker)
        with pytest.raises(ToolNotFound):
            await reg.execute("ghost", {}, session=default_session)

    async def test_no_scopes_works_without_session(
        self, sample_tools: list[Tool]
    ) -> None:
        """Un tool sans scopes peut s'exécuter même sans session quand
        aucun checker n'est attaché."""
        reg = ToolRegistry()  # pas de checker
        reg.register(sample_tools[2])  # pure_tool
        r = await reg.execute("pure_tool", {"x": 5})
        assert r.success
        assert r.data == 10


# ---------------------------------------------------------------------------
# Permissions
# ---------------------------------------------------------------------------


class TestPermissions:
    async def test_missing_scope_denied(
        self,
        sample_tools: list[Tool],
        checker: PermissionChecker,
        reader_session: Session,
    ) -> None:
        reg = ToolRegistry(checker=checker)
        reg.register_many(sample_tools)
        with pytest.raises(PermissionDenied) as exc:
            await reg.execute(
                "write_thing", {"path": "/x", "content": "data"}, session=reader_session
            )
        assert "fs.write" in exc.value.context["missing"]
        assert exc.value.context["tool"] == "write_thing"

    async def test_dangerous_scope_requires_confirmation(
        self,
        sample_tools: list[Tool],
        checker: PermissionChecker,
        default_session: Session,
    ) -> None:
        """default_session a fs.write, mais le scope est dangereux donc
        confirmation requise. Sans confirmation, on refuse."""
        reg = ToolRegistry(checker=checker)
        reg.register_many(sample_tools)
        with pytest.raises(PermissionDenied) as exc:
            await reg.execute(
                "write_thing",
                {"path": "/x", "content": "data"},
                session=default_session,
                confirmed=False,
            )
        assert exc.value.context["reason"] == "requires_confirmation"

    async def test_dangerous_scope_passes_when_confirmed(
        self,
        sample_tools: list[Tool],
        checker: PermissionChecker,
        default_session: Session,
    ) -> None:
        reg = ToolRegistry(checker=checker)
        reg.register_many(sample_tools)
        r = await reg.execute(
            "write_thing",
            {"path": "/x", "content": "data"},
            session=default_session,
            confirmed=True,
        )
        assert r.success
        assert r.meta["written"] == 4

    async def test_session_required_when_checker_present(
        self,
        sample_tools: list[Tool],
        checker: PermissionChecker,
    ) -> None:
        reg = ToolRegistry(checker=checker)
        reg.register(sample_tools[0])
        with pytest.raises(PermissionDenied):
            await reg.execute("read_thing", {"path": "/x"}, session=None)

    async def test_elevation_grants_access(
        self,
        sample_tools: list[Tool],
        policy: PermissionPolicy,
        checker: PermissionChecker,
        reader_session: Session,
    ) -> None:
        """Le reader peut écrire après élévation temporaire."""
        reg = ToolRegistry(checker=checker)
        reg.register_many(sample_tools)
        grant_elevation(policy, reader_session, [Scopes.FS_WRITE], duration_s=60)
        r = await reg.execute(
            "write_thing",
            {"path": "/x", "content": "ok"},
            session=reader_session,
            confirmed=True,  # toujours requis car scope dangereux
        )
        assert r.success


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


class TestAudit:
    async def test_successful_call_logs_start_and_end(
        self,
        sample_tools: list[Tool],
        checker: PermissionChecker,
        audit: AuditLogger,
        default_session: Session,
        tmp_path: Path,
    ) -> None:
        reg = ToolRegistry(checker=checker, audit=audit)
        reg.register_many(sample_tools)
        await reg.execute("read_thing", {"path": "/x"}, session=default_session)
        audit.close()

        events = list(read_audit_log(tmp_path / "audit.jsonl"))
        types = [e["event_type"] for e in events]
        assert "tool.call.start" in types
        assert "tool.call.end" in types

    async def test_failed_call_logs_error(
        self,
        checker: PermissionChecker,
        audit: AuditLogger,
        default_session: Session,
        tmp_path: Path,
    ) -> None:
        @tool()
        def boom() -> ToolResult:
            raise ValueError("explicit boom")

        reg = ToolRegistry(checker=checker, audit=audit)
        reg.register(boom)
        await reg.execute("boom", {}, session=default_session)
        audit.close()

        events = list(read_audit_log(tmp_path / "audit.jsonl"))
        types = [e["event_type"] for e in events]
        assert "tool.call.error" in types

    async def test_permission_denied_logs_event(
        self,
        sample_tools: list[Tool],
        checker: PermissionChecker,
        audit: AuditLogger,
        reader_session: Session,
        tmp_path: Path,
    ) -> None:
        reg = ToolRegistry(checker=checker, audit=audit)
        reg.register_many(sample_tools)
        with pytest.raises(PermissionDenied):
            await reg.execute(
                "write_thing", {"path": "/x", "content": "c"}, session=reader_session
            )
        audit.close()
        events = list(read_audit_log(tmp_path / "audit.jsonl"))
        types = [e["event_type"] for e in events]
        assert "permission.denied" in types


# ---------------------------------------------------------------------------
# Context injection
# ---------------------------------------------------------------------------


class TestContextInjection:
    async def test_ctx_receives_session_and_call_id(
        self,
        checker: PermissionChecker,
        default_session: Session,
    ) -> None:
        captured: dict = {}

        @tool()
        def grab_ctx(ctx: ToolContext) -> ToolResult:
            captured["session_id"] = ctx.session.session_id
            captured["call_id"] = ctx.call_id
            return ToolResult.ok()

        reg = ToolRegistry(checker=checker)
        reg.register(grab_ctx)
        await reg.execute(
            "grab_ctx", {}, session=default_session, call_id="my-call-1"
        )
        assert captured["session_id"] == default_session.session_id
        assert captured["call_id"] == "my-call-1"
