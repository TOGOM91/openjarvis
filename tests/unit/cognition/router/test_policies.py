"""Tests des politiques de routage."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.adapters.llm.base import GenerationOptions
from jarvis.cognition.router.policies import (
    RoutingPolicy,
    TaskPolicy,
    TaskType,
)
from jarvis.platform.errors import ConfigError


# ---------------------------------------------------------------------------
# TaskPolicy
# ---------------------------------------------------------------------------


class TestTaskPolicy:
    def test_candidates_preferred_first(self) -> None:
        tp = TaskPolicy(preferred="A", fallbacks=["B", "C"])
        assert tp.candidates == ["A", "B", "C"]

    def test_candidates_dedup(self) -> None:
        tp = TaskPolicy(preferred="A", fallbacks=["A", "B", "B"])
        assert tp.candidates == ["A", "B"]

    def test_to_generation_options_from_policy(self) -> None:
        tp = TaskPolicy(
            preferred="X",
            options={"temperature": 0.2, "max_tokens": 100},
        )
        opts = tp.to_generation_options()
        assert opts.temperature == 0.2
        assert opts.max_tokens == 100

    def test_override_replaces_policy_values(self) -> None:
        tp = TaskPolicy(preferred="X", options={"temperature": 0.2, "max_tokens": 100})
        opts = tp.to_generation_options(GenerationOptions(temperature=0.9))
        assert opts.temperature == 0.9  # surchargé
        assert opts.max_tokens == 100   # conservé

    def test_override_none_values_dont_replace(self) -> None:
        """None dans override = 'pas spécifié' → ne doit pas écraser."""
        tp = TaskPolicy(preferred="X", options={"temperature": 0.5})
        opts = tp.to_generation_options(GenerationOptions(max_tokens=50))
        assert opts.temperature == 0.5  # conservé (override.temperature is None)
        assert opts.max_tokens == 50

    def test_rejects_unknown_field(self) -> None:
        with pytest.raises(Exception):
            TaskPolicy(preferred="X", typo_field=42)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# RoutingPolicy
# ---------------------------------------------------------------------------


class TestRoutingPolicy:
    def test_default_default_model(self) -> None:
        rp = RoutingPolicy()
        assert rp.default_model == "qwen3:4b"

    def test_policy_for_unknown_task_falls_back_to_default(self) -> None:
        rp = RoutingPolicy(default_model="my-model")
        tp = rp.policy_for(TaskType.PLANNING)
        assert tp.preferred == "my-model"
        assert tp.fallbacks == []

    def test_policy_for_known_task(self) -> None:
        rp = RoutingPolicy(
            tasks={TaskType.PLANNING: TaskPolicy(preferred="big", fallbacks=["small"])}
        )
        tp = rp.policy_for(TaskType.PLANNING)
        assert tp.preferred == "big"
        assert tp.fallbacks == ["small"]

    def test_all_referenced_models(self) -> None:
        rp = RoutingPolicy(
            default_model="default-m",
            tasks={
                TaskType.PLANNING: TaskPolicy(preferred="A", fallbacks=["B"]),
                TaskType.CODE: TaskPolicy(preferred="C"),
                TaskType.CHAT: TaskPolicy(preferred="A"),  # doublon volontaire
            },
        )
        models = rp.all_referenced_models()
        # Ordre : default puis preferred/fallback dans l'ordre d'insertion, dédupé
        assert models[0] == "default-m"
        assert set(models) == {"default-m", "A", "B", "C"}


# ---------------------------------------------------------------------------
# Chargement YAML
# ---------------------------------------------------------------------------


class TestYAMLLoading:
    def test_load_full_policy(self, tmp_path: Path) -> None:
        p = tmp_path / "models.yaml"
        p.write_text(
            """
default_model: qwen3:4b
tasks:
  planning:
    preferred: qwen3:14b
    fallbacks: [qwen3:8b, qwen3:4b]
    options:
      temperature: 0.2
      max_tokens: 2048
  code:
    preferred: deepseek-coder:6.7b
    fallbacks: []
    options:
      temperature: 0.1
""",
            encoding="utf-8",
        )
        rp = RoutingPolicy.load(p)
        assert rp.default_model == "qwen3:4b"
        pl = rp.policy_for(TaskType.PLANNING)
        assert pl.preferred == "qwen3:14b"
        assert pl.fallbacks == ["qwen3:8b", "qwen3:4b"]
        assert pl.options["temperature"] == 0.2

    def test_load_real_default_models_yaml(self) -> None:
        """Le ``config/models.yaml`` réel du projet doit être valide."""
        repo_root = Path(__file__).resolve().parents[4]
        cfg = repo_root / "config" / "models.yaml"
        if not cfg.exists():
            pytest.skip("config/models.yaml absent")
        rp = RoutingPolicy.load(cfg)
        # Chaque TaskType déclaré dans models.yaml doit produire une policy valide
        for tt in [TaskType.PLANNING, TaskType.CRITIC, TaskType.CODE]:
            tp = rp.policy_for(tt)
            assert tp.preferred  # non vide
            # Les options doivent passer la validation GenerationOptions
            tp.to_generation_options()

    def test_load_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError):
            RoutingPolicy.load(tmp_path / "missing.yaml")

    def test_load_invalid_yaml_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text("tasks: [unclosed", encoding="utf-8")
        with pytest.raises(ConfigError):
            RoutingPolicy.load(p)

    def test_load_unknown_task_type_rejected(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text(
            "tasks:\n  not_a_real_task:\n    preferred: x\n", encoding="utf-8"
        )
        with pytest.raises(ConfigError):
            RoutingPolicy.load(p)
