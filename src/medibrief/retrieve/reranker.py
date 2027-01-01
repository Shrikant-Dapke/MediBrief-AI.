"""Local CPU MedCPT Cross-Encoder reranker (`ncbi/MedCPT-Cross-Encoder`).

Scores (query, candidate_passage) pairs 100% locally on CPU with zero external API calls.
Returns both raw cross-encoder logits (for faithful ordering) and sigmoid-calibrated
confidence scores in [0.0, 1.0].
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from medibrief.kb.schemas import KBChunk
from medibrief.retrieve.embeddings import load_hf_local_first, prepare_local_hf_cache

MEDCPT_CROSS_ENCODER_MODEL = "ncbi/MedCPT-Cross-Encoder"


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


class MedCPTReranker:
    """Lazy-loaded local CPU pairwise biomedical cross-encoder reranker."""

    def __init__(
        self,
        *,
        models_dir: Path | None = None,
        model_name: str = MEDCPT_CROSS_ENCODER_MODEL,
        max_length: int = 320,
        batch_size: int = 16,
    ) -> None:
        self._models_dir = models_dir or Path("./data/models")
        self._model_name = model_name
        self._max_length = max_length
        self._batch_size = batch_size
        self._tok: Any | None = None
        self._model: Any | None = None

    def _ensure_model(self) -> tuple[Any, Any]:
        if self._tok is not None and self._model is not None:
            return self._tok, self._model

        prepare_local_hf_cache(self._models_dir, (self._model_name,))
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tok = load_hf_local_first(AutoTokenizer.from_pretrained, self._model_name)
        self._model = load_hf_local_first(
            AutoModelForSequenceClassification.from_pretrained, self._model_name
        )
        self._model.to("cpu")
        self._model.eval()
        return self._tok, self._model

    def score_pairs(self, query: str, chunks: list[KBChunk]) -> list[tuple[float, float]]:
        """Score each candidate chunk against query.

        Returns list of (raw_logit, sigmoid_confidence) tuples aligned with `chunks`.
        """
        if not chunks:
            return []
        import torch

        tok, model = self._ensure_model()
        pairs: list[list[str]] = []
        for c in chunks:
            alias_suffix = f" ({', '.join(c.aliases[:4])})" if c.aliases else ""
            pairs.append([query, f"{c.title}{alias_suffix}. {c.text}"])
        results: list[tuple[float, float]] = []

        with torch.no_grad():
            for start in range(0, len(pairs), self._batch_size):
                batch = pairs[start : start + self._batch_size]
                encoded = tok(
                    batch,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                    max_length=self._max_length,
                )
                logits = model(**encoded).logits.squeeze(dim=-1)
                if logits.ndim == 0:
                    vals = [float(logits.item())]
                else:
                    vals = [float(v) for v in logits.cpu().tolist()]
                for val in vals:
                    results.append((round(val, 4), round(_sigmoid(val), 4)))
        return results
