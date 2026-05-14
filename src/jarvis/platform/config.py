"""Configuration typée de Jarvis.

Architecture :
- Trois sources, par ordre de priorité croissante :
    1. valeurs par défaut codées dans les modèles Pydantic
    2. fichier YAML (``config/default.yaml`` par défaut)
    3. variables d'environnement (préfixe ``JARVIS__``)
- Le chargement est explicite (``Settings.load()``) — pas de singleton magique.
  L'objet ``Settings`` est ensuite injecté dans les modules qui en ont besoin.
- Toute config invalide → ``ConfigError`` immédiate. Pas de démarrage dégradé.

Conventions :
- Les chemins (``workspace``, ``data_dir``, ``audit.path``) sont expansés
  (``~`` → home utilisateur) et résolus en absolu au chargement.
- Les chemins relatifs sont résolus sous ``data_dir`` quand c'est sémantique
  (ex: ``audit.path``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from jarvis.platform.errors import ConfigError

# ---------------------------------------------------------------------------
# Sous-modèles
# ---------------------------------------------------------------------------


class SystemConfig(BaseModel):
    """Paramètres système globaux."""

    model_config = {"validate_default": True}

    name: str = "jarvis"
    workspace: Path = Field(default="~/.jarvis/workspace")
    data_dir: Path = Field(default="~/.jarvis/data")
    log_level: str = "INFO"

    @field_validator("workspace", "data_dir", mode="before")
    @classmethod
    def _expand(cls, v: Any) -> Path:
        if isinstance(v, (str, Path)):
            v = os.path.expandvars(os.path.expanduser(str(v)))
        return Path(v).resolve()

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        v = v.upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v not in allowed:
            raise ValueError(f"log_level doit être un de {allowed}, reçu : {v}")
        return v


class AuditConfig(BaseModel):
    """Configuration du journal d'audit (JSONL append-only)."""

    enabled: bool = True
    path: str = "audit/actions.jsonl"  # relatif à data_dir
    rotation_size_mb: int = Field(default=100, ge=1)

    def resolved_path(self, data_dir: Path) -> Path:
        """Chemin absolu du fichier d'audit, résolu sous data_dir."""
        p = Path(self.path)
        if not p.is_absolute():
            p = data_dir / p
        return p


class OrchestratorConfig(BaseModel):
    """Paramètres de la boucle d'orchestration."""

    max_iterations: int = Field(default=5, ge=1, le=50)
    cycle_timeout_s: int = Field(default=300, ge=1)


class SandboxConfig(BaseModel):
    """Limites des subprocess sandboxés."""

    shell_timeout_s: int = Field(default=30, ge=1, le=3600)
    max_memory_mb: int = Field(default=1024, ge=0)


class BrowserAdapterConfig(BaseModel):
    """Config de l'adapter navigateur."""

    enabled: bool = False
    type: str = "playwright"
    headless: bool = True
    user_agent: str | None = None


class DesktopAdapterConfig(BaseModel):
    """Config de l'adapter desktop."""

    enabled: bool = False
    type: str = "pyautogui"
    failsafe: bool = True


class VisionAdapterConfig(BaseModel):
    """Config de l'adapter vision/OCR."""

    ocr: str = "noop"  # noop | paddle (à venir)


class STTAdapterConfig(BaseModel):
    """Config Speech-to-Text."""

    enabled: bool = False
    type: str = "whisper"  # whisper | noop
    model_size: str = "base"  # tiny | base | small | medium | large
    device: str = "cpu"
    compute_type: str = "int8"
    language: str | None = "fr"


class TTSAdapterConfig(BaseModel):
    """Config Text-to-Speech."""

    enabled: bool = False
    type: str = "edge"  # edge | noop
    voice: str = "fr-FR-DeniseNeural"
    rate: str = "+0%"
    pitch: str = "+0Hz"


class AdaptersConfig(BaseModel):
    """Configuration des adapters optionnels."""

    browser: BrowserAdapterConfig = Field(default_factory=BrowserAdapterConfig)
    desktop: DesktopAdapterConfig = Field(default_factory=DesktopAdapterConfig)
    vision: VisionAdapterConfig = Field(default_factory=VisionAdapterConfig)
    stt: STTAdapterConfig = Field(default_factory=STTAdapterConfig)
    tts: TTSAdapterConfig = Field(default_factory=TTSAdapterConfig)


class AuthConfig(BaseModel):
    """Configuration de l'authentification."""

    # Si False, on tolère les requêtes locales sans token. Les requêtes
    # remote sont *toujours* soumises à auth quel que soit ce flag.
    require_local_auth: bool = False
    # Chemin du fichier JSON de tokens. Si relatif, résolu sous data_dir.
    tokens_path: str = "auth.json"
    # Au premier démarrage, on génère un token admin et on l'affiche
    # dans les logs. Mettre False pour interdire cette auto-création.
    bootstrap_admin_token: bool = True


class MemoryConfig(BaseModel):
    """Configuration de la mémoire."""
    # Si True, on combine working (RAM) + episodic (SQLite) → persistance.
    persistent: bool = True
    # Chemin SQLite, relatif à data_dir si non absolu.
    sqlite_path: str = "memory.sqlite"
    # Taille du cache RAM (WorkingMemory).
    working_size: int = 1000


# ---------------------------------------------------------------------------
# Modèle racine
# ---------------------------------------------------------------------------


class Settings(BaseSettings):
    """Configuration racine.

    Construit via ``Settings.load(config_file=...)``. Ne pas instancier
    directement avec ``Settings()`` sauf en test.
    """

    model_config = SettingsConfigDict(
        env_prefix="JARVIS__",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",  # refuse les clés inconnues — détecte les typos
    )

    system: SystemConfig = Field(default_factory=SystemConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    adapters: AdaptersConfig = Field(default_factory=AdaptersConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)

    # ---------------------- Chargement ------------------------------------
    @classmethod
    def load(cls, config_file: str | Path | None = None) -> Settings:
        """Charge la config depuis YAML + env.

        Priorité (croissante) : defaults Pydantic < YAML < variables d'env.

        Args:
            config_file: chemin du YAML. Si None, lit ``JARVIS_CONFIG_FILE``
                en env, sinon ``./config/default.yaml``.

        Raises:
            ConfigError: si le fichier YAML est introuvable, malformé,
                ou si la validation Pydantic échoue.
        """
        path = cls._resolve_config_path(config_file)
        yaml_data = cls._read_yaml(path)
        # Lire les overrides d'env JARVIS__SECTION__KEY=value et les fusionner
        # par-dessus le YAML.
        env_overrides = cls._collect_env_overrides()
        merged = _deep_merge(yaml_data, env_overrides)
        try:
            # On bypasse les sources env de BaseSettings (déjà fusionnées
            # manuellement) en passant explicitement les valeurs.
            return cls.model_validate(merged)
        except Exception as e:  # noqa: BLE001 - on convertit en ConfigError
            raise ConfigError(
                f"Configuration invalide : {e}",
                context={"config_file": str(path), "yaml_data_keys": list(yaml_data.keys())},
            ) from e

    @staticmethod
    def _resolve_config_path(config_file: str | Path | None) -> Path:
        if config_file is not None:
            return Path(config_file)
        env_val = os.environ.get("JARVIS_CONFIG_FILE")
        if env_val:
            return Path(env_val)
        return Path("config/default.yaml")

    @staticmethod
    def _read_yaml(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise ConfigError(
                f"Fichier de configuration introuvable : {path}",
                context={"path": str(path)},
            )
        try:
            with path.open("r", encoding="utf-8") as f:
                raw = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ConfigError(
                f"YAML invalide dans {path} : {e}",
                context={"path": str(path)},
            ) from e
        if raw is None:
            return {}
        if not isinstance(raw, dict):
            raise ConfigError(
                f"Le fichier de config doit être un mapping YAML, pas {type(raw).__name__}",
                context={"path": str(path)},
            )
        return raw

    @staticmethod
    def _collect_env_overrides() -> dict[str, Any]:
        """Convertit les variables JARVIS__SECTION__KEY=value en dict imbriqué.

        Exemple :
            JARVIS__SYSTEM__LOG_LEVEL=DEBUG
            JARVIS__ORCHESTRATOR__MAX_ITERATIONS=10
        devient :
            {"system": {"log_level": "DEBUG"},
             "orchestrator": {"max_iterations": 10}}

        Les valeurs restent des chaînes — Pydantic se charge du cast typé.
        """
        prefix = "JARVIS__"
        out: dict[str, Any] = {}
        for key, value in os.environ.items():
            if not key.startswith(prefix):
                continue
            path_keys = [seg.lower() for seg in key[len(prefix):].split("__") if seg]
            if not path_keys:
                continue
            node = out
            for seg in path_keys[:-1]:
                node = node.setdefault(seg, {})
                if not isinstance(node, dict):
                    # collision : un parent est une feuille, on ignore l'override
                    node = {}
                    break
            else:
                node[path_keys[-1]] = value
        return out

    # ---------------------- Utilitaires -----------------------------------
    def ensure_directories(self) -> None:
        """Crée les répertoires nécessaires (workspace, data_dir, audit).

        À appeler une fois au démarrage du système, après chargement de la
        config. Idempotent.
        """
        self.system.workspace.mkdir(parents=True, exist_ok=True)
        self.system.data_dir.mkdir(parents=True, exist_ok=True)
        if self.audit.enabled:
            audit_path = self.audit.resolved_path(self.system.data_dir)
            audit_path.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Utilitaires internes
# ---------------------------------------------------------------------------


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Fusion récursive : les clés de ``override`` priment sur ``base``.

    - Si les deux côtés sont des dicts, on descend récursivement.
    - Sinon, ``override`` remplace ``base``.
    - Ne mute aucun des deux dicts d'entrée.
    """
    out: dict[str, Any] = dict(base)
    for key, value in override.items():
        if (
            key in out
            and isinstance(out[key], dict)
            and isinstance(value, dict)
        ):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out
