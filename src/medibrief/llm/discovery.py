"""Live NVIDIA NIM catalog discovery and synthetic structured-output probe CLI.

Run via:
    uv run python -m medibrief.llm.discovery
    uv run python -m medibrief.llm.discovery --filter nemotron
    uv run python -m medibrief.llm.discovery --probe-structured <verified-model-id>
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from medibrief.config import MedibriefSettings
from medibrief.llm.exceptions import LLMProviderError
from medibrief.llm.providers.nvidia_nim import NvidiaNimProvider
from medibrief.llm.types import ModelRole, StructuredOutputMode

ALL_ROLES: tuple[str, ...] = ("classification", "extraction", "writer", "planning", "judge")


def inspect_nvidia_models(
    settings: MedibriefSettings | None = None,
    *,
    name_filter: str | None = None,
    probe_structured_model: str | None = None,
    provider: NvidiaNimProvider | None = None,
) -> dict[str, Any]:
    """Query live NVIDIA NIM GET /v1/models and optional synthetic structured-output probe."""
    cfg = settings or MedibriefSettings()
    substring = name_filter.lower().strip() if name_filter else None

    if provider is None and not cfg.has_nvidia_api_key():
        return {
            "configured": False,
            "base_url": cfg.nvidia_nim_base_url,
            "total_count": 0,
            "models": [],
            "configured_roles": {
                role: {"model": cfg.nvidia_model_for_role(role), "verified": False}
                for role in ALL_ROLES
            },
            "structured_probe": None,
            "error": None,
        }

    owns_provider = provider is None
    nim = provider or NvidiaNimProvider(
        api_key=cfg.nvidia_api_key,
        base_url=cfg.nvidia_nim_base_url,
        role_models={
            ModelRole.CLASSIFICATION: cfg.nvidia_model_for_role("classification"),
            ModelRole.EXTRACTION: cfg.nvidia_model_for_role("extraction"),
            ModelRole.WRITER: cfg.nvidia_model_for_role("writer"),
            ModelRole.PLANNING: cfg.nvidia_model_for_role("planning"),
            ModelRole.JUDGE: cfg.nvidia_model_for_role("judge"),
        },
        timeout_seconds=min(cfg.nvidia_timeout_seconds, 30.0),
        structured_output_mode=StructuredOutputMode(cfg.nvidia_structured_output_mode),
    )

    try:
        models = nim.list_models(force_refresh=True)
        model_ids = [m.id for m in models]
        filtered_ids = [
            mid for mid in model_ids if not substring or substring in mid.lower()
        ]
        role_status = {
            role: {
                "model": cfg.nvidia_model_for_role(role),
                "verified": (
                    cfg.nvidia_model_for_role(role) in model_ids
                    if cfg.nvidia_model_for_role(role)
                    else False
                ),
            }
            for role in ALL_ROLES
        }

        probe_result: dict[str, Any] | None = None
        if probe_structured_model:
            if probe_structured_model not in model_ids:
                probe_result = {
                    "model": probe_structured_model,
                    "in_catalog": False,
                    "ok": False,
                    "parsed_json": None,
                    "error": "Model ID not found in live GET /v1/models catalog.",
                }
            else:
                try:
                    resp = nim.verify_structured_output(probe_structured_model)
                    probe_result = {
                        "model": resp.model,
                        "in_catalog": True,
                        "ok": True,
                        "parsed_json": resp.parsed_json,
                        "latency_ms": resp.latency_ms,
                        "error": None,
                    }
                except LLMProviderError as exc:
                    probe_result = {
                        "model": probe_structured_model,
                        "in_catalog": True,
                        "ok": False,
                        "parsed_json": None,
                        "error": str(exc),
                    }

        return {
            "configured": True,
            "base_url": cfg.nvidia_nim_base_url,
            "total_count": len(model_ids),
            "models": filtered_ids,
            "configured_roles": role_status,
            "structured_probe": probe_result,
            "error": None,
        }
    except LLMProviderError as exc:
        return {
            "configured": True,
            "base_url": cfg.nvidia_nim_base_url,
            "total_count": 0,
            "models": [],
            "configured_roles": {
                role: {"model": cfg.nvidia_model_for_role(role), "verified": False}
                for role in ALL_ROLES
            },
            "structured_probe": None,
            "error": str(exc),
        }
    finally:
        if owns_provider:
            nim.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect live NVIDIA NIM /v1/models catalog for Medibrief AI."
    )
    parser.add_argument(
        "--filter",
        dest="name_filter",
        default=None,
        help=(
            "Optional case-insensitive substring filter for model IDs "
            "(e.g., nemotron, poolside, llama)."
        ),
    )
    parser.add_argument(
        "--probe-structured",
        dest="probe_structured",
        default=None,
        help=(
            "Optional verified model ID to test OpenAI json_schema structured-output support "
            "using a strictly synthetic toy prompt."
        ),
    )
    args = parser.parse_args(argv)

    result = inspect_nvidia_models(
        name_filter=args.name_filter,
        probe_structured_model=args.probe_structured,
    )

    print("=== Medibrief AI — NVIDIA NIM Live Model Discovery ===")
    print(f"Endpoint: {result['base_url']} | API key configured: {result['configured']}")
    if result.get("error"):
        print(f"Error: {result['error']}")
        return 1
    if not result["configured"]:
        print("NVIDIA_API_KEY not set. Set NVIDIA_API_KEY in .env to query live GET /v1/models.")
        return 0

    models = result["models"]
    print(f"Total live models: {result['total_count']} (matching filter: {len(models)})")
    for model_id in models[:40]:
        print(f"  - {model_id}")
    if len(models) > 40:
        print(f"  ... ({len(models) - 40} more; pass --filter to narrow)")

    print("\nConfigured role verification:")
    for role, status in result["configured_roles"].items():
        print(f"  - {role}: {status['model']} (verified={status['verified']})")

    probe = result.get("structured_probe")
    if probe is not None:
        print("\nSynthetic structured-output probe:")
        print(
            f"  model={probe['model']} in_catalog={probe['in_catalog']} "
            f"ok={probe['ok']} parsed_json={probe.get('parsed_json')}"
        )
        if probe.get("error"):
            print(f"  error={probe['error']}")
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
