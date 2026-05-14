"""Tool registry — catalogue, dispatch, permissions, audit.

Le ``ToolRegistry`` est l'unique point d'entrée pour exécuter un tool.
Il :

1. Maintient le catalogue des tools enregistrés (par nom).
2. Vérifie les permissions de la session avant exécution.
3. Logue chaque appel dans l'audit (start + end + résultat).
4. Délègue l'exécution à ``execute_tool_func`` qui mesure la durée et
   convertit les exceptions inattendues en ``ToolResult.fail``.

Sécurité — points critiques :
- *Permission deny* lève ``PermissionDenied`` et l'appel n'est pas exécuté.
  C'est volontaire : on ne veut pas qu'un tool soit jamais "tenté" sans droit.
- Le ``requires_confirmation`` au niveau du tool ET le flag ``dangerous``
  d'un scope déclenchent une confirmation. L'orchestrateur doit gérer cette
  confirmation *avant* d'appeler le registry (sinon le registry refuse).

Convention : un appel passe par ``registry.execute(name, arguments, session,
*, confirmed=False)``. Le flag ``confirmed`` est positionné à True par
l'orchestrateur quand l'utilisateur a explicitement accepté.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from jarvis.capabilities.tools.base import (
    Tool,
    ToolContext,
    ToolResult,
    execute_tool_func,
)
from jarvis.platform.errors import (
    PermissionDenied,
    ToolExecutionError,
    ToolNotFound,
)

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Catalogue de tools + dispatch avec permissions et audit.

    Args:
        checker: ``PermissionChecker`` de la couche platform. Si None, les
            checks sont skippés (utile pour des tests purs, mais à proscrire
            en prod).
        audit: ``AuditLogger`` de la couche platform. Si None, pas d'audit
            (idem : utile en test, à proscrire en prod).
        sandbox: ``Sandbox`` de la couche platform, exposé via ToolContext
            aux tools qui en ont besoin (shell, etc.).
        settings: ``Settings`` du système, exposés via ToolContext.
    """

    def __init__(
        self,
        checker: Any = None,
        audit: Any = None,
        sandbox: Any = None,
        settings: Any = None,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self.checker = checker
        self.audit = audit
        self.sandbox = sandbox
        self.settings = settings

    # ---------------------- Enregistrement --------------------------------
    def register(self, tool_obj: Tool, *, replace: bool = False) -> None:
        """Enregistre un tool dans le catalogue.

        Raises:
            ToolExecutionError: si un tool du même nom est déjà enregistré
                et ``replace=False``.
        """
        if tool_obj.name in self._tools and not replace:
            raise ToolExecutionError(
                f"Tool '{tool_obj.name}' déjà enregistré",
                context={"tool": tool_obj.name},
            )
        self._tools[tool_obj.name] = tool_obj
        logger.debug("Tool enregistré : %s (scopes=%s)", tool_obj.name, tool_obj.scopes)

    def register_many(self, tools: list[Tool], *, replace: bool = False) -> None:
        for t in tools:
            self.register(t, replace=replace)

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    # ---------------------- Introspection ---------------------------------
    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ToolNotFound(
                f"Tool inconnu : '{name}'",
                context={"available": sorted(self._tools.keys())},
            )
        return self._tools[name]

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def llm_definitions(self, session: Any = None) -> list[dict[str, Any]]:
        """Liste les tools exposables au LLM, optionnellement filtrés
        par les scopes de la session.

        Si ``session`` est fournie, seuls les tools dont *tous* les scopes
        sont accordés à la session sont retournés. Cela évite d'exposer
        au LLM des tools qu'il ne peut pas exécuter — il ne perd pas de
        tokens à les considérer.
        """
        defs = []
        for t in self._tools.values():
            if session is not None and t.scopes:
                active = session.active_scopes()
                if not all(s in active for s in t.scopes):
                    continue
            defs.append(t.to_llm_definition())
        return defs

    # ---------------------- Dispatch --------------------------------------
    async def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        session: Any = None,
        *,
        confirmed: bool = False,
        call_id: str | None = None,
    ) -> ToolResult:
        """Exécute un tool par nom.

        Args:
            name: nom du tool enregistré.
            arguments: arguments à valider et passer.
            session: session de permissions. Si None et qu'un checker est
                attaché, on lève PermissionDenied. Si checker=None, skippé.
            confirmed: True si l'orchestrateur a déjà obtenu la confirmation
                user pour un tool dangereux ou requires_confirmation.
            call_id: identifiant injecté dans le contexte (utile pour
                corréler les events d'audit). Auto-généré si absent.

        Raises:
            ToolNotFound: tool inconnu.
            PermissionDenied: scopes manquants OU confirmation requise mais
                pas accordée.
        """
        arguments = arguments or {}
        call_id = call_id or f"call_{uuid.uuid4().hex[:12]}"
        tool_obj = self.get(name)

        # --- Audit : début d'appel ---
        self._audit_start(name, arguments, session, call_id)

        # --- Vérification permissions ---
        self._enforce_permissions(tool_obj, session, confirmed, call_id)

        # --- Construction du contexte ---
        ctx = ToolContext(
            session=session,
            audit=self.audit,
            settings=self.settings,
            sandbox=self.sandbox,
            call_id=call_id,
        )

        # --- Exécution ---
        result = await execute_tool_func(tool_obj, arguments, ctx=ctx)

        # --- Audit : fin d'appel ---
        self._audit_end(name, session, call_id, result)
        return result

    # ---------------------- Internes : permissions & audit ---------------
    def _enforce_permissions(
        self,
        tool_obj: Tool,
        session: Any,
        confirmed: bool,
        call_id: str,
    ) -> None:
        """Lève PermissionDenied si l'exécution est interdite."""
        if self.checker is None:
            # Mode test sans checker : on log un warning si en prod ce serait grave.
            if tool_obj.scopes:
                logger.warning(
                    "Tool '%s' exécuté sans checker (scopes requis: %s)",
                    tool_obj.name,
                    tool_obj.scopes,
                )
            return

        if session is None:
            raise PermissionDenied(
                f"Aucune session fournie pour '{tool_obj.name}'",
                context={"tool": tool_obj.name, "call_id": call_id},
            )

        # 1) Vérifier les scopes via le checker
        result = self.checker.check(session, tool_obj.scopes)
        if not result.is_allowed:
            self._audit_permission_denied(tool_obj.name, session, call_id, result)
            raise PermissionDenied(
                f"Scopes manquants pour '{tool_obj.name}' : {list(result.missing_scopes)}",
                context={
                    "tool": tool_obj.name,
                    "missing": list(result.missing_scopes),
                    "session_id": getattr(session, "session_id", None),
                    "call_id": call_id,
                },
            )

        # 2) Si l'exécution requiert confirmation (scope dangereux ou flag
        #    explicite sur le tool) et qu'on n'a pas reçu confirmed=True,
        #    on refuse.
        decision_needs_confirm = result.decision.value == "allow_with_confirmation"
        if (tool_obj.requires_confirmation or decision_needs_confirm) and not confirmed:
            raise PermissionDenied(
                f"'{tool_obj.name}' requiert une confirmation utilisateur",
                context={
                    "tool": tool_obj.name,
                    "reason": "requires_confirmation",
                    "session_id": getattr(session, "session_id", None),
                    "call_id": call_id,
                },
            )

    def _audit_start(
        self,
        name: str,
        arguments: dict[str, Any],
        session: Any,
        call_id: str,
    ) -> None:
        if self.audit is None:
            return
        try:
            from jarvis.platform.audit import EventType  # import local : audit optionnel

            self.audit.log(
                EventType.TOOL_CALL_START,
                session_id=getattr(session, "session_id", None),
                payload={
                    "tool": name,
                    "call_id": call_id,
                    "arg_keys": sorted(arguments.keys()),
                },
            )
        except Exception:  # noqa: BLE001
            logger.exception("Audit start échoué pour %s", name)

    def _audit_end(
        self,
        name: str,
        session: Any,
        call_id: str,
        result: ToolResult,
    ) -> None:
        if self.audit is None:
            return
        try:
            from jarvis.platform.audit import EventType

            event = EventType.TOOL_CALL_END if result.success else EventType.TOOL_CALL_ERROR
            self.audit.log(
                event,
                session_id=getattr(session, "session_id", None),
                payload={
                    "tool": name,
                    "call_id": call_id,
                    "result": result.to_audit_dict(),
                },
            )
        except Exception:  # noqa: BLE001
            logger.exception("Audit end échoué pour %s", name)

    def _audit_permission_denied(
        self, name: str, session: Any, call_id: str, check_result: Any
    ) -> None:
        if self.audit is None:
            return
        try:
            from jarvis.platform.audit import EventType

            self.audit.log(
                EventType.PERMISSION_DENIED,
                session_id=getattr(session, "session_id", None),
                payload={
                    "tool": name,
                    "call_id": call_id,
                    "missing": list(check_result.missing_scopes),
                    "reason": check_result.reason,
                },
            )
        except Exception:  # noqa: BLE001
            logger.exception("Audit permission_denied échoué pour %s", name)
