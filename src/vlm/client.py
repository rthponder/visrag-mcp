from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
from pathlib import Path

from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, Field

from src.ingest.models import BBox
from src.retrieval.hybrid import HybridRetriever, SearchHit


class Citation(BaseModel):
    doc_id: str
    page_no: int
    artifact_id: str | None = None
    bbox: BBox | None = None
    justification: str


class GroundedAnswer(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    latency_ms: float = 0.0
    model: str = ""


SYSTEM_PROMPT = """You are a technical documentation assistant.
Answer the user's question using ONLY the provided document page images and text excerpts.
Return valid JSON matching this exact schema:
{
  "answer": "concise, grounded technical answer",
  "citations": [
    {
      "doc_id": "string",
      "page_no": 1,
      "artifact_id": "string or null if citing full page",
      "justification": "short quote or visual evidence from the page/figure"
    }
  ]
}
If the retrieved pages do not contain enough evidence, say so explicitly."""


def encode_image_b64(image_path: str | Path, max_side: int = 1024) -> str:
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class VLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("VLLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("VLLM_API_KEY", "EMPTY")
        self.model = model or os.environ.get("VLLM_MODEL", "qwen2.5vl:7b")
        if not self.base_url:
            raise ValueError("Set VLLM_BASE_URL (e.g. http://localhost:11434/v1)")
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def answer(self, query: str, hits: list[SearchHit], max_images: int = 3) -> GroundedAnswer:
        content: list[dict] = [{"type": "text", "text": f"Question: {query}\n\nRetrieved context:"}]

        artifact_lookup: dict[str, BBox] = {}
        for hit in hits[:max_images]:
            artifact_lines = []
            for art in hit.artifacts:
                artifact_lookup[art.artifact_id] = art.bbox
                artifact_lines.append(
                    f"  - {art.artifact_id} ({art.kind}): {art.caption or 'no caption'}"
                )
            meta_block = (
                f"\n--- Document: {hit.doc_id} | Page {hit.page_no} ---\n"
                f"Artifacts on this page:\n"
                + ("\n".join(artifact_lines) if artifact_lines else "  none")
                + "\n"
                f"Text excerpts:\n" + "\n".join(hit.text_snippets[:2])
            )
            content.append({"type": "text", "text": meta_block})
            b64 = encode_image_b64(hit.page_image_path)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )

        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            temperature=0.0,
            max_tokens=700,
            response_format={"type": "json_object"},
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        raw = resp.choices[0].message.content or "{}"
        parsed = json.loads(raw)

        citations: list[Citation] = []
        for c in parsed.get("citations", []):
            art_id = c.get("artifact_id")
            citations.append(
                Citation(
                    doc_id=c["doc_id"],
                    page_no=int(c["page_no"]),
                    artifact_id=art_id,
                    bbox=artifact_lookup.get(art_id) if art_id else None,
                    justification=c.get("justification", ""),
                )
            )

        return GroundedAnswer(
            answer=parsed.get("answer", ""),
            citations=citations,
            latency_ms=elapsed_ms,
            model=self.model,
        )


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "In Figure 1, what sits right after Multi-Head Attention?"
    retriever = HybridRetriever()
    retriever.load_index()
    hits = retriever.search(query, top_k=3, mode="hybrid")

    vlm = VLMClient()
    result = vlm.answer(query, hits)
    print(result.model_dump_json(indent=2))