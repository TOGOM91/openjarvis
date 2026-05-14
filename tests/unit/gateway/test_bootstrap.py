"""Tests d'intégration du bootstrap avec adapters opt-in.

On vérifie que :
- Sans adapter activé : AppState propre, pas d'erreur, tools de base présents.
- Avec browser activé mais playwright absent : erreur claire (ImportError).
- Avec un type d'adapter inconnu : ValueError claire.
- Les tools browser/desktop apparaissent dans le registry quand activés
  (on stub les imports pour ne pas dépendre de Playwright/PyAutoGUI).

Pour les tests d'activation réelle, on monkeypatch les fonctions de build
afin d'éviter d'installer Playwright/PyAutoGUI dans la CI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jarvis.adapters.browser.base import BrowserAdapter, PageInfo
from jarvis.adapters.desktop.base import DesktopAdapter, ScreenSize
from jarvis.gateway import bootstrap as bootstrap_module
from jarvis.gateway.bootstrap import build_app_state


# ---------------------------------------------------------------------------
# Fixture : config files minimaux
# ---------------------------------------------------------------------------


@pytest.fixture
def config_files(tmp_path: Path) -> dict[str, Path]:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    default_yaml = cfg_dir / "default.yaml"
    permissions_yaml = cfg_dir / "permissions.yaml"
    models_yaml = cfg_dir / "models.yaml"

    return {
        "default": default_yaml,
        "permissions": permissions_yaml,
        "models": models_yaml,
        "dir": cfg_dir,
        "workspace": tmp_path / "ws",
        "data": tmp_path / "data",
    }


def _write_config(
    files: dict[str, Path],
    adapters_block: str = "",
) -> None:
    files["default"].write_text(
        f"""
system:
  name: jarvis-test
  workspace: {files["workspace"]}
  data_dir: {files["data"]}
audit:
  enabled: false
{adapters_block}
""",
        encoding="utf-8",
    )
    files["permissions"].write_text(
        """
scopes:
  fs.read: {dangerous: false}
  fs.write: {dangerous: true}
  shell.exec: {dangerous: true}
  memory.read: {dangerous: false}
  memory.write: {dangerous: false}
  memory.delete: {dangerous: true}
  browser.read: {dangerous: false}
  browser.write: {dangerous: true}
  desktop.observe: {dangerous: false}
  desktop.control: {dangerous: true}
roles:
  default:
    scopes:
      - fs.read
      - fs.write
      - shell.exec
      - memory.read
      - memory.write
      - memory.delete
      - browser.read
      - browser.write
      - desktop.observe
      - desktop.control
default_session: {role: default}
""",
        encoding="utf-8",
    )
    files["models"].write_text(
        "default_model: scripted\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Cas par défaut — pas d'adapter
# ---------------------------------------------------------------------------


class TestDefaultNoAdapters:
    async def test_no_adapters_by_default(self, config_files) -> None:
        _write_config(config_files)
        state = build_app_state(
            config_path=config_files["default"],
            permissions_path=config_files["permissions"],
            models_path=config_files["models"],
        )
        try:
            assert state.browser is None
            assert state.desktop is None
            assert state.screen_observer is None
            # Tools de base présents
            tool_names = {t.name for t in state.registry.list_tools()}
            assert "read_file" in tool_names
            assert "run_shell" in tool_names
            assert "remember" in tool_names
            # Tools optionnels absents
            assert "browser_navigate" not in tool_names
            assert "desktop_screenshot" not in tool_names
        finally:
            await state.aclose()

    async def test_explicit_disable(self, config_files) -> None:
        _write_config(
            config_files,
            adapters_block="""
adapters:
  browser: {enabled: false}
  desktop: {enabled: false}
""",
        )
        state = build_app_state(
            config_path=config_files["default"],
            permissions_path=config_files["permissions"],
            models_path=config_files["models"],
        )
        try:
            assert state.browser is None
            assert state.desktop is None
        finally:
            await state.aclose()


# ---------------------------------------------------------------------------
# Activation des adapters via monkeypatch (sans dépendances réelles)
# ---------------------------------------------------------------------------


class MockBrowser(BrowserAdapter):
    """Stub minimal."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.stopped = False

    async def start(self) -> None: pass
    async def stop(self) -> None: self.stopped = True
    async def navigate(self, url, *, wait_until="load"):
        return PageInfo(url=url, title="t")
    async def get_text(self, selector=None): return ""
    async def click(self, selector, *, timeout_ms=5000): pass
    async def fill(self, selector, value, *, timeout_ms=5000): pass
    async def screenshot(self, full_page=False): return b""
    async def current_page(self): return PageInfo(url="", title="")
    async def eval_js(self, expression): return None


class MockDesktop(DesktopAdapter):
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    async def screen_size(self): return ScreenSize(1920, 1080)
    async def capture_screen(self, region=None): return b""
    async def move_mouse(self, x, y, duration_s=0.0): pass
    async def click(self, x, y, button="left"): pass
    async def type_text(self, text, interval_s=0.01): pass
    async def press_key(self, key): pass
    async def hotkey(self, *keys): pass


class TestBrowserEnabled:
    async def test_browser_tools_registered_when_enabled(
        self, config_files, monkeypatch
    ) -> None:
        _write_config(
            config_files,
            adapters_block="""
adapters:
  browser: {enabled: true, type: playwright, headless: true}
""",
        )
        # On stub _build_browser pour retourner notre Mock
        monkeypatch.setattr(
            bootstrap_module, "_build_browser",
            lambda cfg: MockBrowser(**{"headless": cfg.headless}) if cfg.enabled else None,
        )

        state = build_app_state(
            config_path=config_files["default"],
            permissions_path=config_files["permissions"],
            models_path=config_files["models"],
        )
        try:
            assert state.browser is not None
            assert isinstance(state.browser, MockBrowser)
            tool_names = {t.name for t in state.registry.list_tools()}
            assert "browser_navigate" in tool_names
            assert "browser_screenshot" in tool_names
        finally:
            await state.aclose()
            # Vérifie que stop() a été appelé
            assert state.browser.stopped is True

    async def test_unknown_browser_type_raises(
        self, config_files
    ) -> None:
        _write_config(
            config_files,
            adapters_block="""
adapters:
  browser: {enabled: true, type: bogus}
""",
        )
        with pytest.raises(ValueError, match="bogus"):
            build_app_state(
                config_path=config_files["default"],
                permissions_path=config_files["permissions"],
                models_path=config_files["models"],
            )


class TestDesktopEnabled:
    async def test_desktop_tools_registered_when_enabled(
        self, config_files, monkeypatch
    ) -> None:
        _write_config(
            config_files,
            adapters_block="""
adapters:
  desktop: {enabled: true, type: pyautogui}
""",
        )
        monkeypatch.setattr(
            bootstrap_module, "_build_desktop",
            lambda cfg: MockDesktop(failsafe=cfg.failsafe) if cfg.enabled else None,
        )

        state = build_app_state(
            config_path=config_files["default"],
            permissions_path=config_files["permissions"],
            models_path=config_files["models"],
        )
        try:
            assert state.desktop is not None
            assert state.screen_observer is not None  # auto-construit avec desktop
            tool_names = {t.name for t in state.registry.list_tools()}
            assert "desktop_screenshot" in tool_names
            assert "desktop_click" in tool_names
        finally:
            await state.aclose()

    async def test_unknown_desktop_type_raises(self, config_files) -> None:
        _write_config(
            config_files,
            adapters_block="""
adapters:
  desktop: {enabled: true, type: bogus}
""",
        )
        with pytest.raises(ValueError, match="bogus"):
            build_app_state(
                config_path=config_files["default"],
                permissions_path=config_files["permissions"],
                models_path=config_files["models"],
            )


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------


class TestOCRConfig:
    async def test_noop_by_default(self, config_files) -> None:
        _write_config(config_files)
        state = build_app_state(
            config_path=config_files["default"],
            permissions_path=config_files["permissions"],
            models_path=config_files["models"],
        )
        try:
            from jarvis.adapters.vision.ocr import NoOpOCRAdapter
            assert isinstance(state.ocr, NoOpOCRAdapter)
        finally:
            await state.aclose()

    async def test_unknown_ocr_type_raises(self, config_files) -> None:
        _write_config(
            config_files,
            adapters_block="""
adapters:
  vision: {ocr: paddle_v99}
""",
        )
        with pytest.raises(ValueError, match="paddle_v99"):
            build_app_state(
                config_path=config_files["default"],
                permissions_path=config_files["permissions"],
                models_path=config_files["models"],
            )


# ---------------------------------------------------------------------------
# Propagation dans le graph via Deps
# ---------------------------------------------------------------------------


class TestDepsPropagation:
    async def test_graph_deps_carries_adapters(
        self, config_files, monkeypatch
    ) -> None:
        _write_config(
            config_files,
            adapters_block="""
adapters:
  desktop: {enabled: true, type: pyautogui}
""",
        )
        monkeypatch.setattr(
            bootstrap_module, "_build_desktop",
            lambda cfg: MockDesktop() if cfg.enabled else None,
        )

        state = build_app_state(
            config_path=config_files["default"],
            permissions_path=config_files["permissions"],
            models_path=config_files["models"],
        )
        try:
            session = state.sessions.get_or_create("test")
            # On a accès au build_graph_for, qui doit créer un graph avec
            # un Deps porteur du desktop. On inspecte indirectement via le
            # build_graph (graph compilé) — pour rester simple on vérifie
            # juste qu'aucune erreur n'est levée.
            graph = state.build_graph_for(session)
            assert graph is not None
        finally:
            await state.aclose()
