"""File safety validation, magic-byte MIME detection, demo lockouts, and ephemeral buffers."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from medibrief.ingest.schemas import (
    FileTooLargeError,
    FileValidationError,
    UnsupportedFileTypeError,
    UploadNotAllowedError,
)
from medibrief.privacy.data_class import DataClass, normalize_data_class

MAX_FILE_SIZE_BYTES: int = 20 * 1024 * 1024  # 20 MB (PRD FR-01)
MAX_PAGE_COUNT: int = 25  # 25 pages max (PRD FR-01)

ALLOWED_MIME_TYPES: frozenset[str] = frozenset(
    {
        "application/pdf",
        "image/png",
        "image/jpeg",
        "image/webp",
    }
)

MIME_TO_EXTENSION: dict[str, str] = {
    "application/pdf": ".pdf",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class ValidatedUpload:
    """Validated upload metadata produced before any local parser or OCR runs."""

    filename_sanitized: str
    mime_type: str
    extension: str
    sha256_hash: str
    file_size_bytes: int
    data_class: DataClass


def detect_mime_from_magic_bytes(data: bytes) -> str | None:
    """Inspect leading magic bytes to identify supported PDF or image formats."""
    if not data:
        return None
    # Allow minor leading whitespace before %PDF- header per PDF spec tolerance.
    head = data[:1024]
    if head.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"%PDF-"):
        return "application/pdf"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def sanitize_filename(filename: str) -> str:
    """Strip path traversal, control chars, and unsafe characters from an upload filename."""
    raw = filename.replace("\\", "/").split("/")[-1].strip()
    raw = raw.lstrip(".")
    cleaned = _SAFE_NAME_RE.sub("_", raw).strip("._")
    if not cleaned:
        return "document"
    return cleaned[:120]


def assert_upload_allowed(
    *,
    medibrief_env: str,
    data_class: DataClass | str | None,
    is_bundled_sample: bool = False,
) -> DataClass:
    """Enforce fail-closed DataClass normalization and hf_demo arbitrary-upload lockout."""
    effective = normalize_data_class(data_class)
    if medibrief_env.strip().lower() == "hf_demo":
        if not (is_bundled_sample and effective is DataClass.SYNTHETIC):
            raise UploadNotAllowedError(
                "Arbitrary file uploads are disabled in public demo mode (MEDIBRIEF_ENV=hf_demo). "
                "Select one of the pre-bundled SYNTHETIC sample reports instead."
            )
    return effective


def validate_upload_bytes(
    data: bytes,
    filename: str,
    *,
    claimed_mime: str | None = None,
    medibrief_env: str = "local",
    data_class: DataClass | str | None = None,
    is_bundled_sample: bool = False,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> ValidatedUpload:
    """Validate upload bytes against size, magic-byte MIME, and public-demo policies."""
    effective_class = assert_upload_allowed(
        medibrief_env=medibrief_env,
        data_class=data_class,
        is_bundled_sample=is_bundled_sample,
    )

    if not data:
        raise FileValidationError("Uploaded file is empty (0 bytes).")

    size = len(data)
    if size > max_size_bytes:
        raise FileTooLargeError(
            f"Uploaded file is {size:,} bytes, exceeding the {max_size_bytes:,}-byte limit."
        )

    detected_mime = detect_mime_from_magic_bytes(data)
    if detected_mime not in ALLOWED_MIME_TYPES:
        raise UnsupportedFileTypeError(
            "Unsupported or corrupted file format. Only valid PDF, PNG, JPEG, and WebP "
            "documents are accepted."
        )

    if claimed_mime:
        normalized_claimed = claimed_mime.strip().lower()
        if normalized_claimed == "image/jpg":
            normalized_claimed = "image/jpeg"
        if normalized_claimed in ALLOWED_MIME_TYPES and normalized_claimed != detected_mime:
            raise UnsupportedFileTypeError(
                f"File header ({detected_mime}) does not match declared MIME type "
                f"({claimed_mime})."
            )

    digest = hashlib.sha256(data).hexdigest()
    sanitized = sanitize_filename(filename)
    ext = MIME_TO_EXTENSION[detected_mime]
    if not sanitized.lower().endswith(ext):
        sanitized = f"{Path(sanitized).stem or 'document'}{ext}"

    return ValidatedUpload(
        filename_sanitized=sanitized,
        mime_type=detected_mime,
        extension=ext,
        sha256_hash=digest,
        file_size_bytes=size,
        data_class=effective_class,
    )


@contextmanager
def ephemeral_upload_file(data: bytes, *, suffix: str) -> Iterator[Path]:
    """Write uploaded bytes to a private temp file and guarantee immediate deletion in finally.

    Enforces SECURITY_AND_PRIVACY.md §3.3 (ephemeral raw upload lifecycle).
    """
    fd, raw_path = tempfile.mkstemp(prefix="medibrief_ephemeral_", suffix=suffix)
    path = Path(raw_path)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
        yield path
    finally:
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass
