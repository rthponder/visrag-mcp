from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from src.ingest.models import DocumentManifest, VisualArtifact
from src.retrieval.text_retriever import TextRetriever
from src.retrieval.visual_retriever import VisualRetriever


class SearchHit(BaseModel):
    doc_id: str
    page_no: int
    score: float
    page_image_path: str
    text_snippets: list[str]
    artifacts: list[VisualArtifact]


class HybridRetriever:
    def __init__(
        self,
        processed_dir: str | Path = "data/processed",
        index_dir: str | Path = "data/index",
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.text_retriever = TextRetriever(Path(index_dir) / "text")
        self.visual_retriever = VisualRetriever(Path(index_dir) / "visual")
        self.manifests: dict[str, DocumentManifest] = {}

    def _load_manifests(self) -> list[DocumentManifest]:
        manifests: list[DocumentManifest] = []
        for path in sorted(self.processed_dir.glob("*/manifest.json")):
            m = DocumentManifest.model_validate_json(path.read_text())
            self.manifests[m.doc_id] = m
            manifests.append(m)
        return manifests

    def build_index(self) -> None:
        manifests = self._load_manifests()
        self.text_retriever.build(manifests)
        self.visual_retriever.build(manifests)

    def load_index(self) -> None:
        self._load_manifests()
        self.text_retriever.load()
        self.visual_retriever.load()

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: Literal["text", "visual", "hybrid"] = "hybrid",
        include_artifacts: bool = True,
        text_weight: float = 1.0,
        visual_weight: float = 1.0,
        rrf_k: int = 5,
    ) -> list[SearchHit]:
        text_hits = (
            self.text_retriever.search_pages(query, top_k=top_k)
            if mode in ("text", "hybrid")
            else []
        )
        vis_hits = (
            self.visual_retriever.search_pages(
                query, top_k=top_k, include_artifacts=include_artifacts
            )
            if mode in ("visual", "hybrid")
            else []
        )

        fused: dict[tuple[str, int], float] = defaultdict(float)
        snippets: dict[tuple[str, int], list[str]] = defaultdict(list)

        for rank, (doc_id, page_no, _score, chunks) in enumerate(text_hits, start=1):
            fused[(doc_id, page_no)] += text_weight / (rrf_k + rank)
            snippets[(doc_id, page_no)] = chunks

        for rank, (doc_id, page_no, _score) in enumerate(vis_hits, start=1):
            fused[(doc_id, page_no)] += visual_weight / (rrf_k + rank)

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results: list[SearchHit] = []
        for (doc_id, page_no), score in ranked:
            manifest = self.manifests[doc_id]
            page_img = next(p.image_path for p in manifest.pages if p.page_no == page_no)
            page_artifacts = [a for a in manifest.artifacts if a.page_no == page_no]
            if not snippets[(doc_id, page_no)]:
                snippets[(doc_id, page_no)] = [
                    c.text for c in manifest.chunks if c.page_no == page_no
                ][:2]
            results.append(
                SearchHit(
                    doc_id=doc_id,
                    page_no=page_no,
                    score=round(score, 6),
                    page_image_path=page_img,
                    text_snippets=snippets[(doc_id, page_no)],
                    artifacts=page_artifacts,
                )
            )
        return results


if __name__ == "__main__":
    retriever = HybridRetriever()
    if len(sys.argv) > 1 and sys.argv[1] == "index":
        retriever.build_index()
        print("Built text + visual indexes.")
    else:
        query = " ".join(sys.argv[1:]) or "What sits between Multi-Head Attention and Feed Forward in Figure 1?"
        retriever.load_index()
        for mode in ("text", "visual", "hybrid"):
            hits = retriever.search(query, top_k=3, mode=mode)  # type: ignore[arg-type]
            summary = [(h.doc_id, f"p.{h.page_no}", h.score) for h in hits]
            print(f"[{mode:6s}] {summary}")