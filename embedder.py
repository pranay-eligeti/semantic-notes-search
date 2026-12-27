"""Learned embeddings (all-MiniLM-L6-v2) on CPU.

Set NOTES_EMBED_MODEL to a local model directory to avoid a hub download.
"""
from __future__ import annotations

import os
from pathlib import Path

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


class MiniLMVectors:
    """Loads the model on first use, so keyword-only commands stay fast."""

    def __init__(self, model: str | None = None):
        self.source = model or os.getenv("NOTES_EMBED_MODEL") or MODEL_ID
        # Never record a local filesystem path in indexes or results.
        self.name = f"{MODEL_ID if Path(self.source).exists() else self.source} (learned embeddings)"
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                if os.getenv("NOTES_TORCH_THREADS"):
                    import torch

                    torch.set_num_threads(int(os.environ["NOTES_TORCH_THREADS"]))
                self._model = SentenceTransformer(self.source, device="cpu")
            except (ImportError, OSError) as exc:
                raise RuntimeError(f"Could not load the embedding model: {exc}. "
                                   "Install requirements.txt or use --backend hash.") from exc
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        return self._load().encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()
