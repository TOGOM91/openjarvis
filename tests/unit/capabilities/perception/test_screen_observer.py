"""Tests du ScreenObserver."""

from __future__ import annotations

import pytest

from jarvis.adapters.desktop.base import DesktopAdapter, ScreenSize
from jarvis.adapters.vision.ocr import (
    NoOpOCRAdapter,
    OCRAdapter,
    OCRResult,
    OCRTextBox,
)
from jarvis.capabilities.perception import ScreenObserver


class StubDesktop(DesktopAdapter):
    def __init__(self) -> None:
        self.captured_region = None

    async def screen_size(self) -> ScreenSize:
        return ScreenSize(width=1920, height=1080)

    async def capture_screen(self, region=None) -> bytes:
        self.captured_region = region
        return b"\x89PNG\r\n\x1a\nfake_image"

    async def move_mouse(self, x, y, duration_s=0.0): pass
    async def click(self, x, y, button="left"): pass
    async def type_text(self, text, interval_s=0.01): pass
    async def press_key(self, key): pass
    async def hotkey(self, *keys): pass


class StubOCR(OCRAdapter):
    def __init__(self, result: OCRResult) -> None:
        self.result = result

    async def extract(self, image_bytes: bytes) -> OCRResult:
        return self.result


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestObserve:
    async def test_basic_full_screen(self) -> None:
        obs = ScreenObserver(StubDesktop(), NoOpOCRAdapter())
        result = await obs.observe()
        assert result.image_png.startswith(b"\x89PNG")
        assert result.width == 1920
        assert result.height == 1080
        assert result.full_text == ""  # NoOp

    async def test_region_dimensions(self) -> None:
        obs = ScreenObserver(StubDesktop(), NoOpOCRAdapter())
        result = await obs.observe(region=(10, 20, 300, 400))
        assert result.width == 300
        assert result.height == 400

    async def test_skip_ocr(self) -> None:
        boxes = [OCRTextBox(text="Hello", bbox=(0, 0, 100, 50))]
        ocr_result = OCRResult(boxes=boxes, full_text="Hello")
        obs = ScreenObserver(StubDesktop(), StubOCR(ocr_result))
        result = await obs.observe(run_ocr=False)
        assert result.full_text == ""

    async def test_with_ocr(self) -> None:
        boxes = [
            OCRTextBox(text="Login", bbox=(100, 50, 80, 30)),
            OCRTextBox(text="Password", bbox=(100, 100, 100, 30)),
        ]
        ocr_result = OCRResult(boxes=boxes, full_text="Login\nPassword")
        obs = ScreenObserver(StubDesktop(), StubOCR(ocr_result))
        result = await obs.observe()
        assert result.full_text == "Login\nPassword"
        assert len(result.ocr.boxes) == 2


class TestFindText:
    async def test_find_existing(self) -> None:
        boxes = [
            OCRTextBox(text="Login", bbox=(0, 0, 80, 30)),
            OCRTextBox(text="Cancel", bbox=(100, 0, 80, 30)),
        ]
        obs_result = await ScreenObserver(
            StubDesktop(),
            StubOCR(OCRResult(boxes=boxes, full_text="Login Cancel")),
        ).observe()
        matches = obs_result.find_text("login")  # case-insensitive
        assert len(matches) == 1
        assert matches[0].text == "Login"

    async def test_case_sensitive(self) -> None:
        boxes = [OCRTextBox(text="Login", bbox=(0, 0, 80, 30))]
        obs_result = await ScreenObserver(
            StubDesktop(),
            StubOCR(OCRResult(boxes=boxes, full_text="Login")),
        ).observe()
        assert obs_result.find_text("login", case_sensitive=True) == []
        assert len(obs_result.find_text("Login", case_sensitive=True)) == 1

    async def test_empty_needle(self) -> None:
        obs_result = await ScreenObserver(
            StubDesktop(), NoOpOCRAdapter()
        ).observe()
        assert obs_result.find_text("") == []


class TestImageBase64:
    async def test_encoding(self) -> None:
        import base64
        obs = await ScreenObserver(StubDesktop(), NoOpOCRAdapter()).observe()
        # Doit roundtrip
        assert base64.b64decode(obs.image_base64) == obs.image_png
