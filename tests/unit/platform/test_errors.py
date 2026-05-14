"""Tests de la hiérarchie d'exceptions."""

from __future__ import annotations

import json

import pytest

from jarvis.platform.errors import (
    ConfigError,
    JarvisError,
    PermissionDenied,
    PlatformError,
    ToolExecutionError,
)


class TestJarvisErrorBase:
    def test_message_is_accessible(self) -> None:
        err = JarvisError("oops")
        assert err.message == "oops"
        assert str(err) == "oops"

    def test_context_defaults_to_empty_dict(self) -> None:
        err = JarvisError("oops")
        assert err.context == {}

    def test_context_is_preserved(self) -> None:
        ctx = {"path": "/etc/shadow", "scope": "fs.read"}
        err = JarvisError("denied", context=ctx)
        assert err.context == ctx

    def test_to_dict_is_json_serializable(self) -> None:
        """Contrat critique : l'audit log doit pouvoir sérialiser."""
        err = PermissionDenied(
            "scope manquant",
            context={"required": ["fs.write"], "granted": ["fs.read"]},
        )
        payload = err.to_dict()
        # Doit passer la sérialisation JSON sans exception
        encoded = json.dumps(payload)
        decoded = json.loads(encoded)
        assert decoded["type"] == "PermissionDenied"
        assert decoded["message"] == "scope manquant"
        assert decoded["context"]["required"] == ["fs.write"]


class TestHierarchy:
    """L'orchestrateur route les erreurs par type — la hiérarchie est un
    contrat public qu'on ne peut pas casser sans ADR.
    """

    def test_platform_errors_are_jarvis_errors(self) -> None:
        assert issubclass(PlatformError, JarvisError)

    def test_config_error_is_platform_error(self) -> None:
        assert issubclass(ConfigError, PlatformError)

    def test_permission_denied_is_platform_error(self) -> None:
        assert issubclass(PermissionDenied, PlatformError)

    def test_can_catch_all_platform_errors_via_base(self) -> None:
        with pytest.raises(PlatformError):
            raise PermissionDenied("test")

    def test_can_catch_all_jarvis_errors_via_root(self) -> None:
        with pytest.raises(JarvisError):
            raise ToolExecutionError("test")

    def test_python_exceptions_dont_match_jarvis_root(self) -> None:
        """Important : un bug Python (ValueError, KeyError) ne doit PAS
        être attrapé par un except JarvisError. Sinon on masque les bugs.
        """
        try:
            raise ValueError("bug Python")
        except JarvisError:
            pytest.fail("JarvisError ne doit pas attraper les exceptions Python")
        except ValueError:
            pass  # comportement attendu
