"""L1 — Couche plateforme.

Fournit les briques transverses utilisées par toutes les couches supérieures :
configuration typée, permissions, journal d'audit, sandbox d'exécution.
"""

from jarvis.platform.errors import (
    AuditError,
    CapabilityError,
    CognitionError,
    ConfigError,
    JarvisError,
    LLMResponseError,
    LLMUnavailable,
    MaxIterationsReached,
    MemoryError,
    OrchestrationError,
    PermissionDenied,
    PlanningError,
    PlatformError,
    SandboxError,
    ToolExecutionError,
    ToolNotFound,
)

__all__ = [
    "JarvisError",
    "PlatformError",
    "ConfigError",
    "PermissionDenied",
    "AuditError",
    "SandboxError",
    "CapabilityError",
    "ToolNotFound",
    "ToolExecutionError",
    "MemoryError",
    "CognitionError",
    "LLMUnavailable",
    "LLMResponseError",
    "PlanningError",
    "OrchestrationError",
    "MaxIterationsReached",
]
