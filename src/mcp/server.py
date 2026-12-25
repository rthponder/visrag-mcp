from __future__ import annotations

from pathlib import Path
from typing import Literal

from mcp.server import MCPServer

from src.ingest.parser import parse_pdf
from src.retrieval.hybrid import HybridRetriever
from src.vlm.client import VLMClient

mcp = MCPServer("visrag-mcp")

_retriever: HybridRetriever | None = None
_vlm: VLMClient | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
        if Path("data/index/text/chunks.json").exists():
            _retriever.load_index()
    return _retriever


def get_vlm() -> VLMClient:
    global _vlm
    if _vlm is None:
        _vlm = VLMClient()
    return _vlm


@mcp.tool()
def ingest_document(pdf_path: str) -> dict:
    """Parse a technical PDF into page images, text chunks, and cropped figures/tables, then rebuild indexes."""
    manifest = parse_pdf(pdf_path)
    retriever = get_retriever()
    retriever.build_index()
    return {
        "doc_id": manifest.doc_id,
        "num_pages": manifest.num_pages,
        "num_chunks": len(manifest.chunks),
        "num_artifacts": len(manifest.artifacts),
    }


@mcp.tool()
def search_multimodal(
    query: str,
    top_k: int = 5,
    mode: Literal["text", "visual", "hybrid"] = "hybrid",
) -> list[dict]:
    """Search indexed technical PDFs across text (BM25 + dense) and visual (ColQwen2) modalities."""
    hits = get_retriever().search(query, top_k=top_k, mode=mode)
    return [h.model_dump() for h in hits]


@mcp.tool()
def answer_with_citations(
    query: str,
    top_k: int = 3,
    mode: Literal["text", "visual", "hybrid"] = "hybrid",
) -> dict:
    """Retrieve the most relevant pages/figures and synthesize a grounded answer with page and bounding-box citations."""
    hits = get_retriever().search(query, top_k=top_k, mode=mode)
    if not hits:
        return {"answer": "No indexed documents matched the query.", "citations": []}
    result = get_vlm().answer(query, hits, max_images=top_k)
    return result.model_dump()


if __name__ == "__main__":
    mcp.run()