"""File safety validation, pure-Python image decoding, blur/quality assessment, and PDF text extraction."""

from __future__ import annotations

import math
import re
import struct
import zlib
from pathlib import Path
from typing import Iterable

from .config import PipelineConfig
from .models import ImageQualityReport


_SCRIPT_OR_EXEC_PREFIXES: tuple[bytes, ...] = (
    b"MZ",        # PE/EXE/DLL
    b"\x7fELF",   # ELF executable
    b"#!",        # Shell / script shebang
    b"<?php",
    b"<!DOCTYPE html",
    b"<html",
    b"<script",
    b"<svg",
)

_PDF_UNSAFE_TOKENS: tuple[bytes, ...] = (
    b"/JavaScript",
    b"/JS",
    b"/Launch",
    b"/EmbeddedFile",
    b"/RichMedia",
)


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def validate_attachment_bytes(
    filename: str,
    content: bytes,
    config: PipelineConfig,
) -> tuple[bool, str | None, str]:
    """Validate extension, size, magic signature, and absence of unsafe active payloads.

    Returns (is_safe, rejection_reason, normalized_ext).
    """
    if not filename or "\x00" in filename or ".." in Path(filename).parts:
        return False, "unsafe_filename", ""

    ext = Path(filename).suffix.lower()
    if ext not in config.allowed_attachment_extensions:
        return False, f"disallowed_extension:{ext or 'none'}", ext

    if not content:
        return False, "empty_file", ext

    if len(content) > config.max_attachment_bytes:
        return False, "file_too_large", ext

    head_lower = content[:256].lstrip().lower()
    for sig in _SCRIPT_OR_EXEC_PREFIXES:
        if content.startswith(sig) or head_lower.startswith(sig.lower()):
            return False, "unsafe_executable_or_script_signature", ext

    # Magic-byte verification matching extension
    if ext == ".png":
        if not content.startswith(b"\x89PNG\r\n\x1a\n"):
            return False, "magic_bytes_mismatch_png", ext
    elif ext in (".jpg", ".jpeg"):
        if not content.startswith(b"\xff\xd8\xff"):
            return False, "magic_bytes_mismatch_jpeg", ext
    elif ext == ".gif":
        if not (content.startswith(b"GIF87a") or content.startswith(b"GIF89a")):
            return False, "magic_bytes_mismatch_gif", ext
    elif ext == ".bmp":
        if not content.startswith(b"BM"):
            return False, "magic_bytes_mismatch_bmp", ext
    elif ext == ".webp":
        if not (len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WEBP"):
            return False, "magic_bytes_mismatch_webp", ext
    elif ext in (".tiff",):
        if not (content.startswith(b"II*\x00") or content.startswith(b"MM\x00*")):
            return False, "magic_bytes_mismatch_tiff", ext
    elif ext in (".pgm", ".ppm"):
        if not (content[:2] in (b"P2", b"P3", b"P5", b"P6")):
            return False, "magic_bytes_mismatch_pnm", ext
    elif ext == ".pdf":
        if not content.lstrip().startswith(b"%PDF-"):
            return False, "magic_bytes_mismatch_pdf", ext
        for token in _PDF_UNSAFE_TOKENS:
            if token in content:
                return False, f"unsafe_pdf_active_content:{token.decode('ascii')}", ext

    return True, None, ext


def extract_image_metadata_strings(content: bytes, ext: str) -> list[str]:
    """Extract embedded text chunks / comments from PNG, JPEG, GIF, or raw ASCII regions."""
    texts: list[str] = []
    if ext == ".png" and content.startswith(b"\x89PNG\r\n\x1a\n"):
        pos = 8
        while pos + 12 <= len(content):
            length = struct.unpack(">I", content[pos : pos + 4])[0]
            ctype = content[pos + 4 : pos + 8]
            data_start = pos + 8
            data_end = data_start + length
            if data_end + 4 > len(content):
                break
            chunk_data = content[data_start:data_end]
            if ctype == b"tEXt":
                texts.append(chunk_data.replace(b"\x00", b": ").decode("utf-8", errors="ignore"))
            elif ctype == b"zTXt":
                nul = chunk_data.find(b"\x00")
                if nul != -1 and nul + 2 <= len(chunk_data):
                    key = chunk_data[:nul].decode("utf-8", errors="ignore")
                    try:
                        val = zlib.decompress(chunk_data[nul + 2 :]).decode("utf-8", errors="ignore")
                        texts.append(f"{key}: {val}")
                    except zlib.error:
                        pass
            elif ctype == b"iTXt":
                texts.append(chunk_data.replace(b"\x00", b" ").decode("utf-8", errors="ignore"))
            pos = data_end + 4
            if ctype == b"IEND":
                break
    elif ext in (".jpg", ".jpeg") and content.startswith(b"\xff\xd8"):
        pos = 2
        while pos + 4 <= len(content):
            if content[pos] != 0xFF:
                break
            marker = content[pos + 1]
            if marker == 0xD9 or marker == 0xDA:  # EOI or SOS
                break
            if marker == 0x00 or (0xD0 <= marker <= 0xD8):
                pos += 2
                continue
            seg_len = struct.unpack(">H", content[pos + 2 : pos + 4])[0]
            if seg_len < 2 or pos + 2 + seg_len > len(content):
                break
            seg_data = content[pos + 4 : pos + 2 + seg_len]
            if marker in (0xFE, 0xE1):  # COM or APP1/EXIF
                texts.append(seg_data.decode("utf-8", errors="ignore"))
            pos += 2 + seg_len
    return [t.strip() for t in texts if t and t.strip()]


def _decode_png_grayscale(content: bytes) -> tuple[int, int, list[list[int]]] | None:
    """Decode non-interlaced 8-bit PNG (grayscale/RGB/RGBA) into grayscale rows."""
    if not content.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_parts: list[bytes] = []
    palette: list[tuple[int, int, int]] = []

    while pos + 12 <= len(content):
        length = struct.unpack(">I", content[pos : pos + 4])[0]
        ctype = content[pos + 4 : pos + 8]
        data = content[pos + 8 : pos + 8 + length]
        if pos + 12 + length > len(content):
            return None
        if ctype == b"IHDR" and len(data) == 13:
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(
                ">IIBBBBB", data
            )
        elif ctype == b"PLTE":
            palette = [
                (data[i], data[i + 1], data[i + 2])
                for i in range(0, len(data) - 2, 3)
            ]
        elif ctype == b"IDAT":
            idat_parts.append(data)
        elif ctype == b"IEND":
            break
        pos += 12 + length

    if width <= 0 or height <= 0 or interlace != 0 or bit_depth != 8:
        return None
    channels_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    bpp = channels_map.get(color_type)
    if bpp is None:
        return None

    try:
        raw = zlib.decompress(b"".join(idat_parts))
    except zlib.error:
        return None

    stride = width * bpp
    expected_len = height * (1 + stride)
    if len(raw) < expected_len:
        return None

    rows_bytes: list[bytearray] = []
    idx = 0
    for r in range(height):
        ftype = raw[idx]
        idx += 1
        scan = bytearray(raw[idx : idx + stride])
        idx += stride
        prev = rows_bytes[r - 1] if r > 0 else bytearray(stride)

        if ftype == 1:  # Sub
            for i in range(bpp, stride):
                scan[i] = (scan[i] + scan[i - bpp]) & 0xFF
        elif ftype == 2:  # Up
            for i in range(stride):
                scan[i] = (scan[i] + prev[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        rows_bytes.append(scan)

    gray: list[list[int]] = []
    for scan in rows_bytes:
        row: list[int] = []
        for c in range(width):
            off = c * bpp
            if color_type in (0, 4):
                row.append(scan[off])
            elif color_type == 3:
                pi = scan[off]
                if pi < len(palette):
                    r, g, b = palette[pi]
                    row.append((299 * r + 587 * g + 114 * b) // 1000)
                else:
                    row.append(pi)
            else:  # RGB / RGBA
                r, g, b = scan[off], scan[off + 1], scan[off + 2]
                row.append((299 * r + 587 * g + 114 * b) // 1000)
        gray.append(row)
    return width, height, gray


def _decode_pgm_ppm_grayscale(content: bytes) -> tuple[int, int, list[list[int]]] | None:
    """Decode binary P5 (PGM) or P6 (PPM) images into grayscale rows."""
    if not content[:2] in (b"P5", b"P6"):
        return None
    # Parse header tokens skipping comments
    tokens: list[bytes] = []
    i = 0
    n = len(content)
    while i < n and len(tokens) < 4:
        while i < n and chr(content[i]).isspace():
            i += 1
        if i < n and content[i : i + 1] == b"#":
            while i < n and content[i : i + 1] != b"\n":
                i += 1
            continue
        start = i
        while i < n and not chr(content[i]).isspace():
            i += 1
        if start < i:
            tokens.append(content[start:i])
    if len(tokens) < 4:
        return None
    magic = tokens[0]
    width, height, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    if width <= 0 or height <= 0 or maxval <= 0 or maxval > 255:
        return None
    pixel_data = content[i + 1 :]
    channels = 1 if magic == b"P5" else 3
    if len(pixel_data) < width * height * channels:
        return None
    gray: list[list[int]] = []
    pos = 0
    for _ in range(height):
        row: list[int] = []
        for _ in range(width):
            if channels == 1:
                row.append(pixel_data[pos])
            else:
                r, g, b = pixel_data[pos], pixel_data[pos + 1], pixel_data[pos + 2]
                row.append((299 * r + 587 * g + 114 * b) // 1000)
            pos += channels
        gray.append(row)
    return width, height, gray


def _decode_jpeg_dimensions(content: bytes) -> tuple[int, int] | None:
    """Extract (width, height) from JPEG SOF marker."""
    if not content.startswith(b"\xff\xd8"):
        return None
    pos = 2
    while pos + 9 <= len(content):
        if content[pos] != 0xFF:
            break
        marker = content[pos + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", content[pos + 5 : pos + 9])
            return w, h
        if marker == 0xD9 or marker == 0xDA:
            break
        if marker == 0x00 or (0xD0 <= marker <= 0xD8):
            pos += 2
            continue
        seg_len = struct.unpack(">H", content[pos + 2 : pos + 4])[0]
        if seg_len < 2:
            break
        pos += 2 + seg_len
    return None


def compute_laplacian_and_contrast(gray: list[list[int]]) -> tuple[float, float]:
    """Compute Laplacian variance (blur metric) and pixel intensity standard deviation."""
    h = len(gray)
    w = len(gray[0]) if h else 0
    if h < 3 or w < 3:
        return 0.0, 0.0

    # Downsample stride if huge image so pure Python stays fast (<5ms)
    step_y = max(1, h // 256)
    step_x = max(1, w // 256)

    samples: list[int] = []
    lap_vals: list[float] = []
    for y in range(1, h - 1, step_y):
        row_up = gray[y - 1]
        row_mid = gray[y]
        row_dn = gray[y + 1]
        for x in range(1, w - 1, step_x):
            center = row_mid[x]
            samples.append(center)
            lap = (
                row_up[x] + row_dn[x] + row_mid[x - 1] + row_mid[x + 1] - 4 * center
            )
            lap_vals.append(float(lap))

    if not lap_vals:
        return 0.0, 0.0

    lap_mean = sum(lap_vals) / len(lap_vals)
    lap_var = sum((v - lap_mean) ** 2 for v in lap_vals) / len(lap_vals)

    pix_mean = sum(samples) / len(samples)
    pix_std = math.sqrt(sum((p - pix_mean) ** 2 for p in samples) / len(samples))
    return round(lap_var, 3), round(pix_std, 3)


def assess_image_quality(
    content: bytes,
    ext: str,
    config: PipelineConfig,
) -> ImageQualityReport:
    """Assess image dimensions, sharpness (Laplacian variance), and contrast."""
    decoded: tuple[int, int, list[list[int]]] | None = None
    if ext == ".png":
        decoded = _decode_png_grayscale(content)
    elif ext in (".pgm", ".ppm"):
        decoded = _decode_pgm_ppm_grayscale(content)

    if decoded is not None:
        width, height, gray = decoded
        lap_var, contrast = compute_laplacian_and_contrast(gray)
        reasons: list[str] = []
        if width < config.min_image_width or height < config.min_image_height:
            reasons.append(f"resolution_too_low:{width}x{height}")
        if contrast < config.min_image_contrast_std:
            reasons.append(f"contrast_too_low:{contrast:.2f}")
        if lap_var < config.min_laplacian_variance:
            reasons.append(f"image_too_blurry:laplacian_var={lap_var:.2f}")
        return ImageQualityReport(
            acceptable=len(reasons) == 0,
            width=width,
            height=height,
            laplacian_variance=lap_var,
            contrast_std=contrast,
            reasons=reasons,
        )

    if ext in (".jpg", ".jpeg"):
        dims = _decode_jpeg_dimensions(content)
        if dims is None:
            return ImageQualityReport(
                acceptable=False,
                reasons=["corrupted_or_unreadable_jpeg"],
            )
        w, h = dims
        if w < config.min_image_width or h < config.min_image_height:
            return ImageQualityReport(
                acceptable=False,
                width=w,
                height=h,
                reasons=[f"resolution_too_low:{w}x{h}"],
            )
        return ImageQualityReport(acceptable=True, width=w, height=h)

    return ImageQualityReport(acceptable=True)


_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
_PDF_TEXT_OP_RE = re.compile(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*(?:Tj|'|\"|\])")
_PDF_TJ_ARRAY_RE = re.compile(r"\[(.*?)\]\s*TJ", re.DOTALL)


def _unescape_pdf_literal(s: str) -> str:
    return (
        s.replace(r"\(", "(")
        .replace(r"\)", ")")
        .replace(r"\\", "\\")
        .replace(r"\n", "\n")
        .replace(r"\r", "\r")
        .replace(r"\t", "\t")
    )


def extract_pdf_text(content: bytes) -> str:
    """Pure-Python PDF text extractor supporting plain and FlateDecode content streams."""
    chunks: list[str] = []

    def _scan_stream_text(raw_stream: bytes) -> None:
        text = raw_stream.decode("latin-1", errors="ignore")
        # Extract literal strings from TJ arrays and Tj operators
        for arr_m in _PDF_TJ_ARRAY_RE.finditer(text):
            arr_body = arr_m.group(1)
            parts = [
                _unescape_pdf_literal(m.group(1))
                for m in re.finditer(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", arr_body)
            ]
            if parts:
                chunks.append("".join(parts))
        for m in _PDF_TEXT_OP_RE.finditer(text):
            val = _unescape_pdf_literal(m.group(1))
            if val.strip():
                chunks.append(val)

    streams = list(_PDF_STREAM_RE.finditer(content))
    for sm in streams:
        body = sm.group(1)
        decompressed: bytes | None = None
        try:
            decompressed = zlib.decompress(body)
        except zlib.error:
            decompressed = None
        _scan_stream_text(decompressed if decompressed is not None else body)

    if not streams:
        _scan_stream_text(content)

    # Deduplicate consecutive identical segments and join cleanly
    cleaned = [line.strip() for line in chunks if line.strip()]
    return "\n".join(cleaned)


def encode_png_grayscale(gray: list[list[int]], metadata: dict[str, str] | None = None) -> bytes:
    """Helper to encode a grayscale pixel matrix into a valid PNG (used for testing/tooling)."""
    height = len(gray)
    width = len(gray[0]) if height else 0

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    raw = bytearray()
    for row in gray:
        raw.append(0)  # Filter type None
        raw.extend(max(0, min(255, p)) for p in row)
    idat = zlib.compress(bytes(raw))

    parts = [b"\x89PNG\r\n\x1a\n", _chunk(b"IHDR", ihdr)]
    if metadata:
        for k, v in metadata.items():
            parts.append(_chunk(b"tEXt", f"{k}\x00{v}".encode("utf-8")))
    parts.append(_chunk(b"IDAT", idat))
    parts.append(_chunk(b"IEND", b""))
    return b"".join(parts)
