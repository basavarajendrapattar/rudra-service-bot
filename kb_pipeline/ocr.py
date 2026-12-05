"""Pluggable OCR and PDF text extraction with quality and hidden-instruction inspection."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .config import PipelineConfig
from .media import (
    assess_image_quality,
    extract_image_metadata_strings,
    extract_pdf_text,
)
from .models import AttachmentKind, ImageQualityReport


@dataclass
class OCRResult:
    """Output from OCR / PDF text extraction."""

    text: str
    confidence: float
    quality: ImageQualityReport
    metadata_texts: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    simulated_duration_seconds: float = 0.0


class OCREngine(Protocol):
    """Protocol for OCR and document text extraction backends."""

    def extract(
        self,
        *,
        content: bytes,
        filename: str,
        ext: str,
        kind: AttachmentKind,
        config: PipelineConfig,
    ) -> OCRResult:
        ...


class BuiltinOCREngine:
    """Zero-dependency PDF/image analyzer with optional Tesseract/pdftotext CLI and Gemini Vision."""

    def __init__(
        self,
        *,
        use_system_binaries: bool = True,
        llm_generator: Any | None = None,
    ) -> None:
        self.use_system_binaries = use_system_binaries
        self.llm_generator = llm_generator

    def extract(
        self,
        *,
        content: bytes,
        filename: str,
        ext: str,
        kind: AttachmentKind,
        config: PipelineConfig,
    ) -> OCRResult:
        if ext == ".pdf":
            return self._extract_pdf(content, config)

        quality = assess_image_quality(content, ext, config)
        metadata_texts = extract_image_metadata_strings(content, ext)
        warnings: list[str] = list(quality.reasons)

        text = ""
        confidence = 0.0

        tesseract_bin = shutil.which("tesseract") if self.use_system_binaries else None
        if tesseract_bin and quality.acceptable:
            with tempfile.NamedTemporaryFile(suffix=ext) as tmp:
                tmp.write(content)
                tmp.flush()
                proc = subprocess.run(
                    [tesseract_bin, tmp.name, "stdout", "--psm", "6"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    text = proc.stdout.strip()
                    confidence = 0.85

        if not text and quality.acceptable and self.llm_generator is not None:
            mime_map = {
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".webp": "image/webp",
                ".bmp": "image/bmp",
                ".gif": "image/gif",
            }
            vision_fn = getattr(self.llm_generator, "extract_image_text", None)
            if callable(vision_fn) and getattr(self.llm_generator, "enabled", False):
                vis_txt = vision_fn(content, mime_map.get(ext, "image/png"))
                if vis_txt and vis_txt.strip():
                    text = vis_txt.strip()
                    confidence = 0.88

        if not quality.acceptable:
            confidence = min(confidence, 0.25)

        return OCRResult(
            text=text,
            confidence=confidence,
            quality=quality,
            metadata_texts=metadata_texts,
            warnings=warnings,
        )

    def _extract_pdf(self, content: bytes, config: PipelineConfig) -> OCRResult:
        text = extract_pdf_text(content)
        pdftotext_bin = shutil.which("pdftotext") if self.use_system_binaries else None
        if not text and pdftotext_bin:
            with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
                tmp.write(content)
                tmp.flush()
                proc = subprocess.run(
                    [pdftotext_bin, tmp.name, "-"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if proc.returncode == 0:
                    text = proc.stdout.strip()

        if text.strip():
            return OCRResult(
                text=text.strip(),
                confidence=0.95,
                quality=ImageQualityReport(acceptable=True),
            )
        return OCRResult(
            text="",
            confidence=0.10,
            quality=ImageQualityReport(
                acceptable=False,
                reasons=["pdf_contains_no_extractable_text"],
            ),
            warnings=["pdf_contains_no_extractable_text"],
        )
