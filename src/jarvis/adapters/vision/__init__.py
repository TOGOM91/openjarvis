"""Adapters de vision (OCR, capture, traitement image)."""

from jarvis.adapters.vision.ocr import OCRAdapter, OCRResult, NoOpOCRAdapter

__all__ = ["OCRAdapter", "OCRResult", "NoOpOCRAdapter"]
