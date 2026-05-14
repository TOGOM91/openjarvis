"""Politique de routage multi-modèle.

Charge ``config/models.yaml`` et expose deux objets :
- ``TaskType``      : énumération des types de tâches connus.
- ``RoutingPolicy`` : ensemble des règles ``TaskType → TaskPolicy``.

Le routage est intentionnellement déclaratif : on peut changer de stratégie
(passer Qwen3 sur Llama3, ajouter un fallback cloud, etc.) sans toucher au
code Python. C'est aussi ce qui rendra possible de faire varier la stratégie
selon l'environnement (laptop perso vs serveur GPU).
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from jarvis.adapters.llm.base import GenerationOptions
from jarvis.platform.errors import ConfigError


# ---------------------------------------------------------------------------
# Énumération
# ---------------------------------------------------------------------------


class TaskType(str, Enum):
    """Types de tâches cognitives reconnus par le routeur.

    Cette énumération est *fermée* — pour ajouter un nouveau type, modifier
    le code (et la config). L'objectif est de forcer une réflexion : un
    nouveau type signale un nouveau pattern de prompt et probablement un
    nouveau modèle préféré.
    """

    PLANNING = "planning"             # planner : décomposition d'intent en plan
    FAST_REACT = "fast_react"         # réactions rapides, classification
    CODE = "code"                     # génération/analyse de code
    VISION = "vision"                 # multimodal image
    SUMMARIZATION = "summarization"   # résumés
    CRITIC = "critic"                 # vérification de résultats
    EMBEDDING = "embedding"           # vecteurs pour RAG
    CHAT = "chat"                     # conversation libre


# ---------------------------------------------------------------------------
# Modèles de configuration
# ---------------------------------------------------------------------------


class TaskPolicy(BaseModel):
    """Politique de routage pour un type de tâche donné."""

    model_config = ConfigDict(extra="forbid")

    preferred: str
    fallbacks: list[str] = Field(default_factory=list)
    # Options de génération par défaut pour cette tâche
    options: dict[str, Any] = Field(default_factory=dict)

    @property
    def candidates(self) -> list[str]:
        """Liste ordonnée preferred puis fallbacks, sans doublons."""
        seen: set[str] = set()
        out: list[str] = []
        for m in [self.preferred, *self.fallbacks]:
            if m and m not in seen:
                out.append(m)
                seen.add(m)
        return out

    def to_generation_options(
        self, override: GenerationOptions | None = None
    ) -> GenerationOptions:
        """Construit un ``GenerationOptions`` à partir des options de la
        policy, surchargé par ``override`` si fourni.

        Les valeurs ``None`` de ``override`` ne surchargent pas (None = "pas
        spécifié"). C'est important pour que les appelants puissent
        ne fournir que les champs qui les intéressent.
        """
        # Valeurs de base depuis la policy
        base = GenerationOptions.model_validate(self.options)
        if override is None:
            return base
        # Merge : on prend les valeurs non-None de override
        merged_data = base.model_dump()
        for key, value in override.model_dump().items():
            if value is None:
                continue
            # Pour les listes/dicts vides, on garde la valeur de base si non vide
            if isinstance(value, list) and not value and merged_data.get(key):
                continue
            merged_data[key] = value
        return GenerationOptions.model_validate(merged_data)


class RoutingPolicy(BaseModel):
    """Politique globale de routage.

    Charge depuis YAML via ``RoutingPolicy.load(path)``.
    """

    model_config = ConfigDict(extra="forbid")

    default_model: str = "qwen3:4b"
    tasks: dict[TaskType, TaskPolicy] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> RoutingPolicy:
        """Charge la politique depuis un fichier YAML."""
        p = Path(path)
        if not p.exists():
            raise ConfigError(
                f"Fichier de routage introuvable : {p}",
                context={"path": str(p)},
            )
        try:
            with p.open("r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            raise ConfigError(
                f"YAML invalide dans {p} : {e}",
                context={"path": str(p)},
            ) from e
        try:
            return cls.model_validate(raw)
        except Exception as e:  # noqa: BLE001
            raise ConfigError(
                f"Politique de routage invalide : {e}",
                context={"path": str(p)},
            ) from e

    def policy_for(self, task_type: TaskType) -> TaskPolicy:
        """Retourne la politique pour un type de tâche.

        Si aucune politique n'est définie pour ce type, retourne une
        politique implicite pointant sur ``default_model``.
        """
        if task_type in self.tasks:
            return self.tasks[task_type]
        return TaskPolicy(preferred=self.default_model)

    def all_referenced_models(self) -> list[str]:
        """Liste tous les modèles référencés dans la policy (utile pour
        précharger Ollama au démarrage)."""
        seen: set[str] = set()
        out: list[str] = []
        for name in [self.default_model]:
            if name and name not in seen:
                out.append(name)
                seen.add(name)
        for tp in self.tasks.values():
            for name in tp.candidates:
                if name and name not in seen:
                    out.append(name)
                    seen.add(name)
        return out
