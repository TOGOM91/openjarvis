"""Tests basiques de l'OCR (interface + NoOp)."""

from __future__ import annotations

import pytest

from jarvis.adapters.vision.ocr import (
    NoOpOCRAdapter,
    OCRResult,
    OCRTextBox,
)


class TestOCRResult:
    def test_empty(self) -> None:
        r = OCRResult.empty()
        assert r.boxes == []
        assert r.full_text == ""

    def test_with_boxes(self) -> None:
        boxes = [OCRTextBox(text="hi", bbox=(0, 0, 10, 10), confidence=0.9)]
        r = OCRResult(boxes=boxes, full_text="hi")
        assert r.boxes[0].text == "hi"
        assert r.boxes[0].confidence == 0.9


class TestNoOpOCRAdapter:
    async def test_extracts_empty(self) -> None:
        adapter = NoOpOCRAdapter()
        result = await adapter.extract(b"fake png")
        assert result.boxes == []
        assert result.full_text == ""
