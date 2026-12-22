"""Embedding service supporting Gemini, OpenAI, and deterministic offline fallback."""

import hashlib
import math
import re
from typing import Sequence

from drone_analyst.config import Settings

_SYNONYM_GROUPS: dict[str, list[str]] = {
    "vehicle": ["truck", "car", "van", "suv", "pickup", "f150", "ford", "sedan", "delivery"],
    "truck": ["pickup", "f150", "ford", "lorry", "delivery", "vehicle"],
    "person": ["human", "individual", "pedestrian", "intruder", "trespasser", "loiterer", "man", "woman"],
    "loitering": ["lingering", "standing", "prowling", "waiting", "suspicious"],
    "midnight": ["night", "nighttime", "curfew", "dark", "00:01", "00:00"],
    "gate": ["entrance", "entry", "main_gate", "doorway", "driveway"],
    "garage": ["carport", "bay", "parking"],
}

_TOKEN_TO_CANONICAL: dict[str, list[str]] = {}
for _head, _members in _SYNONYM_GROUPS.items():
    _TOKEN_TO_CANONICAL.setdefault(_head, []).append(_head)
    for _m in _members:
        _TOKEN_TO_CANONICAL.setdefault(_m, []).append(_head)


def _deterministic_embed(text: str, dim: int = 384) -> list[float]:
    """Produce a normalized deterministic semantic-hashed vector for offline/test search."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9_:]+", text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec

    weighted_terms: list[tuple[str, float]] = []
    for tok in tokens:
        weighted_terms.append((tok, 1.0))
        for canon in _TOKEN_TO_CANONICAL.get(tok, []):
            weighted_terms.append((f"syn:{canon}", 0.85))
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                weighted_terms.append((f"tri:{tok[i:i+3]}", 0.35))

    for term, weight in weighted_terms:
        digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class EmbeddingService:
    """Thin wrapper over Gemini/OpenAI embeddings with deterministic offline fallback."""

    def __init__(self, settings: Settings, provider_override: str | None = None):
        self.settings = settings
        self.provider = settings.resolve_provider(provider_override)
        self._client = None
        self._dim = 384

        if self.provider == "gemini" and settings.google_api_key:
            try:
                from langchain_google_genai import GoogleGenerativeAIEmbeddings

                self._client = GoogleGenerativeAIEmbeddings(
                    model=settings.gemini_embedding_model,
                    google_api_key=settings.google_api_key,
                )
                self._dim = 3072 if "embedding-001" in settings.gemini_embedding_model else 768
            except Exception:
                self._client = None
                self.provider = "mock"
        elif self.provider == "openai" and settings.openai_api_key:
            try:
                from langchain_openai import OpenAIEmbeddings

                self._client = OpenAIEmbeddings(
                    model=settings.openai_embedding_model,
                    api_key=settings.openai_api_key,
                )
                self._dim = 1536
            except Exception:
                self._client = None
                self.provider = "mock"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_text(self, text: str) -> list[float]:
        """Embed a single text string, falling back cleanly on error or offline mode."""
        if self._client is not None:
            try:
                vec = self._client.embed_query(text)
                if vec:
                    self._dim = len(vec)
                    return [float(x) for x in vec]
            except Exception:
                pass
        return _deterministic_embed(text, dim=self._dim)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of strings."""
        if not texts:
            return []
        if self._client is not None:
            try:
                vecs = self._client.embed_documents(list(texts))
                if vecs:
                    self._dim = len(vecs[0])
                    return [[float(x) for x in v] for v in vecs]
            except Exception:
                pass
        return [_deterministic_embed(t, dim=self._dim) for t in texts]
