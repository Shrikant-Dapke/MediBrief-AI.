"""Regression tests enforcing Medibrief AI's NVIDIA-NIM-only architecture invariants."""

from __future__ import annotations

from pathlib import Path

from medibrief.llm.types import ProviderName

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_only_nvidia_nim_provider_enum_exists() -> None:
    assert [p.value for p in ProviderName] == ["nvidia_nim"]


def test_no_ollama_references_in_active_source_or_config() -> None:
    targets: list[Path] = list((REPO_ROOT / "src").rglob("*.py"))
    targets.extend(
        [
            REPO_ROOT / "pyproject.toml",
            REPO_ROOT / ".env.example",
            REPO_ROOT / "docker-compose.yml",
        ]
    )

    offenders: list[str] = []
    for path in targets:
        content = path.read_text(encoding="utf-8")
        if "ollama" in content.lower():
            offenders.append(str(path.relative_to(REPO_ROOT)))

    assert offenders == [], f"Unexpected Ollama references found in: {offenders}"


def test_no_legacy_project_name_in_source_or_config() -> None:
    targets: list[Path] = list((REPO_ROOT / "src").rglob("*.py"))
    targets.extend(
        [
            REPO_ROOT / "pyproject.toml",
            REPO_ROOT / ".env.example",
            REPO_ROOT / "README.md",
        ]
    )

    offenders: list[str] = []
    for path in targets:
        content = path.read_text(encoding="utf-8")
        lowered = content.lower()
        if "medisumm" in lowered or "medsumm" in lowered:
            offenders.append(str(path.relative_to(REPO_ROOT)))

    assert offenders == [], f"Legacy project naming found in: {offenders}"


def test_no_qwen_references_in_active_source_config_or_eval() -> None:
    this_file = Path(__file__).resolve()
    targets: list[Path] = (
        list((REPO_ROOT / "src").rglob("*.py"))
        + list((REPO_ROOT / "eval").rglob("*.py"))
        + [p for p in (REPO_ROOT / "tests").rglob("*.py") if p.resolve() != this_file]
        + [
            REPO_ROOT / "pyproject.toml",
            REPO_ROOT / ".env.example",
            REPO_ROOT / "docker-compose.yml",
            REPO_ROOT / "LICENSES.md",
            REPO_ROOT / "README.md",
        ]
    )

    offenders: list[str] = []
    for path in targets:
        content = path.read_text(encoding="utf-8")
        if "qwen" in content.lower():
            offenders.append(str(path.relative_to(REPO_ROOT)))

    assert offenders == [], f"Prohibited Qwen references found in: {offenders}"
