from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.ingest.models import DocumentManifest, TextChunk


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class TextRetriever:
    def __init__(
        self,
        index_dir: str | Path = "data/index/text",
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self._encoder: SentenceTransformer | None = None
        self.chunks: list[TextChunk] = []
        self.embeddings: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None

    @property
    def encoder(self) -> SentenceTransformer:
        if self._encoder is None:
            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def build(self, manifests: list[DocumentManifest]) -> None:
        self.chunks = [c for m in manifests for c in m.chunks]
        if not self.chunks:
            return

        texts = [c.text for c in self.chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.embeddings = self.encoder.encode(
            texts, normalize_embeddings=True, show_progress_bar=True
        ).astype(np.float32)

        self.index_dir.mkdir(parents=True, exist_ok=True)
        (self.index_dir / "chunks.json").write_text(
            json.dumps([c.model_dump() for c in self.chunks], indent=2)
        )
        np.save(self.index_dir / "embeddings.npy", self.embeddings)

    def load(self) -> None:
        raw = json.loads((self.index_dir / "chunks.json").read_text())
        self.chunks = [TextChunk(**item) for item in raw]
        self.embeddings = np.load(self.index_dir / "embeddings.npy")
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

    def search_pages(
        self, query: str, top_k: int = 10, rrf_k: int = 60
    ) -> list[tuple[str, int, float, list[str]]]:
        """Returns [(doc_id, page_no, rrf_score, top_chunk_texts)]."""
        if not self.chunks or self.bm25 is None or self.embeddings is None:
            return []

        bm25_scores = self.bm25.get_scores(tokenize(query))
        bm25_order = np.argsort(bm25_scores)[::-1]

        q_vec = self.encoder.encode([query], normalize_embeddings=True)[0].astype(np.float32)
        dense_scores = self.embeddings @ q_vec
        dense_order = np.argsort(dense_scores)[::-1]

        # Fuse chunk-level BM25 + dense rankings into page-level RRF scores
        page_scores: dict[tuple[str, int], float] = defaultdict(float)
        page_chunks: dict[tuple[str, int], list[str]] = defaultdict(list)

        for rank, idx in enumerate(bm25_order[: top_k * 3], start=1):
            c = self.chunks[int(idx)]
            key = (c.doc_id, c.page_no)
            page_scores[key] += 1.0 / (rrf_k + rank)
            if c.text not in page_chunks[key]:
                page_chunks[key].append(c.text)

        for rank, idx in enumerate(dense_order[: top_k * 3], start=1):
            c = self.chunks[int(idx)]
            key = (c.doc_id, c.page_no)
            page_scores[key] += 1.0 / (rrf_k + rank)
            if c.text not in page_chunks[key]:
                page_chunks[key].append(c.text)

        ranked = sorted(page_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(doc_id, page_no, score, page_chunks[(doc_id, page_no)][:2]) for (doc_id, page_no), score in ranked]