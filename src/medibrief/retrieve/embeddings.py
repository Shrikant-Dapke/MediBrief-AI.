"""Local CPU MedCPT biomedical dual encoders (Article-Encoder + Query-Encoder).

Runs 100% locally on CPU via HuggingFace transformers + PyTorch using NCBI's public-domain
MedCPT models (`ncbi/MedCPT-Article-Encoder` and `ncbi/MedCPT-Query-Encoder`).
- Official MedCPT pooling: [CLS] hidden state (768 dimensions) + L2 normalization for Cosine.
- Weights cached on D: drive (`./data/models/hf`, DEC-014) with Windows symlink race guard.
- Zero external embedding API calls; private queries never leave the local machine.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from medibrief.kb.schemas import KBChunk

logger = logging.getLogger(__name__)

MEDCPT_ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"
MEDCPT_QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"
MEDCPT_EMBEDDING_DIM = 768


def prepare_local_hf_cache(models_dir: Path, repo_ids: tuple[str, ...]) -> Path:
    """Configure D-drive HF_HOME and pre-warm Windows symlink detection on the main thread."""
    hf_dir = (models_dir / "hf").resolve()
    hf_hub_dir = hf_dir / "hub"
    hf_hub_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_dir))
    os.environ.setdefault("HF_HUB_CACHE", str(hf_hub_dir))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    try:
        import huggingface_hub.constants as hf_const
        import huggingface_hub.file_download as hf_dl

        prev_cache = Path(hf_const.HF_HUB_CACHE)
        hf_const.HF_HOME = str(hf_dir)
        hf_const.HF_HUB_CACHE = str(hf_hub_dir)
        hf_const.HF_HUB_DISABLE_SYMLINKS_WARNING = True
        if os.name == "nt":
            for root in {hf_hub_dir, prev_cache}:
                for repo_id in repo_ids:
                    folder = f"models--{repo_id.replace('/', '--')}"
                    target = root / folder
                    target.mkdir(parents=True, exist_ok=True)
                    hf_dl.are_symlinks_supported(str(target))
    except Exception as exc:
        logger.debug("Skipped HF symlink pre-warm: %s", exc)
    return hf_dir


def load_hf_local_first(loader_fn: Any, repo_id: str) -> Any:
    """Load cached HuggingFace model/tokenizer offline first to avoid hub HEAD requests."""
    try:
        return loader_fn(repo_id, local_files_only=True)
    except OSError:
        return loader_fn(repo_id)


class MedCPTEmbedder:
    """Lazy-loaded local CPU MedCPT Article and Query embedders (768-dim Cosine)."""

    def __init__(
        self,
        *,
        models_dir: Path | None = None,
        article_model_name: str = MEDCPT_ARTICLE_MODEL,
        query_model_name: str = MEDCPT_QUERY_MODEL,
        max_article_length: int = 512,
        max_query_length: int = 64,
        batch_size: int = 16,
    ) -> None:
        self._models_dir = models_dir or Path("./data/models")
        self._article_model_name = article_model_name
        self._query_model_name = query_model_name
        self._max_article_length = max_article_length
        self._max_query_length = max_query_length
        self._batch_size = batch_size

        self._article_tok: Any | None = None
        self._article_model: Any | None = None
        self._query_tok: Any | None = None
        self._query_model: Any | None = None

    @property
    def embedding_dim(self) -> int:
        return MEDCPT_EMBEDDING_DIM

    def _ensure_article_encoder(self) -> tuple[Any, Any]:
        if self._article_tok is not None and self._article_model is not None:
            return self._article_tok, self._article_model

        prepare_local_hf_cache(self._models_dir, (self._article_model_name,))
        from transformers import AutoModel, AutoTokenizer

        self._article_tok = load_hf_local_first(
            AutoTokenizer.from_pretrained, self._article_model_name
        )
        self._article_model = load_hf_local_first(
            AutoModel.from_pretrained, self._article_model_name
        )
        self._article_model.to("cpu")
        self._article_model.eval()
        return self._article_tok, self._article_model

    def _ensure_query_encoder(self) -> tuple[Any, Any]:
        if self._query_tok is not None and self._query_model is not None:
            return self._query_tok, self._query_model

        prepare_local_hf_cache(self._models_dir, (self._query_model_name,))
        from transformers import AutoModel, AutoTokenizer

        self._query_tok = load_hf_local_first(AutoTokenizer.from_pretrained, self._query_model_name)
        self._query_model = load_hf_local_first(AutoModel.from_pretrained, self._query_model_name)
        self._query_model.to("cpu")
        self._query_model.eval()
        return self._query_tok, self._query_model

    def encode_articles(self, chunks: list[KBChunk]) -> list[list[float]]:
        """Encode KB chunks locally on CPU using MedCPT-Article-Encoder ([title, passage])."""
        if not chunks:
            return []
        import torch
        import torch.nn.functional as F

        tok, model = self._ensure_article_encoder()
        # MedCPT-Article-Encoder expects [title, body] text pairs (NCBI official usage).
        pairs: list[list[str]] = []
        for chunk in chunks:
            alias_suffix = f" ({', '.join(chunk.aliases[:6])})" if chunk.aliases else ""
            title_field = f"{chunk.title}{alias_suffix}"
            pairs.append([title_field, chunk.text])

        vectors: list[list[float]] = []
        with torch.no_grad():
            for start in range(0, len(pairs), self._batch_size):
                batch = pairs[start : start + self._batch_size]
                encoded = tok(
                    batch,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                    max_length=self._max_article_length,
                )
                out = model(**encoded)
                cls_embeds = out.last_hidden_state[:, 0, :]
                normed = F.normalize(cls_embeds, p=2, dim=-1)
                vectors.extend(normed.cpu().tolist())
        return vectors

    def encode_queries(self, queries: list[str]) -> list[list[float]]:
        """Encode medical concept queries locally on CPU using MedCPT-Query-Encoder."""
        if not queries:
            return []
        import torch
        import torch.nn.functional as F

        tok, model = self._ensure_query_encoder()
        vectors: list[list[float]] = []
        with torch.no_grad():
            for start in range(0, len(queries), self._batch_size):
                batch = queries[start : start + self._batch_size]
                encoded = tok(
                    batch,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                    max_length=self._max_query_length,
                )
                out = model(**encoded)
                cls_embeds = out.last_hidden_state[:, 0, :]
                normed = F.normalize(cls_embeds, p=2, dim=-1)
                vectors.extend(normed.cpu().tolist())
        return vectors

    def encode_query(self, query: str) -> list[float]:
        """Encode a single query string into a 768-dim L2-normalized vector."""
        return self.encode_queries([query])[0]

    def release_article_encoder(self) -> None:
        """Unload offline Article-Encoder after indexing to save laptop RAM (TRD §2)."""
        self._article_tok = None
        self._article_model = None
