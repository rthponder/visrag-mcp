from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import torch
from colpali_engine.models import ColQwen2, ColQwen2Processor
from PIL import Image

from src.ingest.models import DocumentManifest


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class VisualRetriever:
    def __init__(
        self,
        index_dir: str | Path = "data/index/visual",
        model_name: str = "vidore/colqwen2-v1.0",
    ) -> None:
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self.device = pick_device()
        self._model: ColQwen2 | None = None
        self._processor: ColQwen2Processor | None = None
        self.meta: list[dict] = []
        self.embeddings: list[torch.Tensor] = []

    def _load_model(self) -> tuple[ColQwen2, ColQwen2Processor]:
        if self._model is None or self._processor is None:
            print(f"Loading {self.model_name} on {self.device}...")
            dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
            self._model = ColQwen2.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                device_map=self.device,
            ).eval()
            self._processor = ColQwen2Processor.from_pretrained(self.model_name)
        return self._model, self._processor

    def build(self, manifests: list[DocumentManifest], batch_size: int = 1) -> None:
        model, processor = self._load_model()
        entries: list[dict] = []
        for m in manifests:
            for p in m.pages:
                entries.append(
                    {
                        "doc_id": m.doc_id,
                        "page_no": p.page_no,
                        "image_path": p.image_path,
                        "kind": "page",
                        "artifact_id": None,
                    }
                )
            for a in m.artifacts:
                if Path(a.image_path).exists():
                    entries.append(
                        {
                            "doc_id": m.doc_id,
                            "page_no": a.page_no,
                            "image_path": a.image_path,
                            "kind": a.kind,
                            "artifact_id": a.artifact_id,
                        }
                    )

        if not entries:
            return

        print(f"Embedding {len(entries)} visual items (pages + figures/tables) on {self.device}...")
        all_embs: list[torch.Tensor] = []
        for start in range(0, len(entries), batch_size):
            batch_entries = entries[start : start + batch_size]
            images: list[Image.Image] = []
            for e in batch_entries:
                img = Image.open(e["image_path"]).convert("RGB")
                img.thumbnail((640, 640))
                images.append(img)

            batch = processor.process_images(images).to(model.device)
            with torch.no_grad():
                embs = model(**batch)
            for emb in embs:
                if torch.isnan(emb).any():
                    raise RuntimeError(f"NaN embedding detected on {self.device}.")
                all_embs.append(emb.cpu().to(torch.float16))

            for img in images:
                img.close()
            if self.device == "mps":
                torch.mps.empty_cache()

            done = min(start + batch_size, len(entries))
            print(f"  [{done}/{len(entries)}] embedded")

        self.meta = entries
        self.embeddings = all_embs

        self.index_dir.mkdir(parents=True, exist_ok=True)
        (self.index_dir / "meta.json").write_text(json.dumps(self.meta, indent=2))
        torch.save(self.embeddings, self.index_dir / "embeddings.pt")

    def load(self) -> None:
        self.meta = json.loads((self.index_dir / "meta.json").read_text())
        self.embeddings = torch.load(
            self.index_dir / "embeddings.pt", map_location="cpu", weights_only=True
        )

    def search_pages(
        self, query: str, top_k: int = 10, include_artifacts: bool = True
    ) -> list[tuple[str, int, float]]:
        """Returns [(doc_id, page_no, max_visual_score)]."""
        if not self.meta or not self.embeddings:
            return []

        model, processor = self._load_model()
        batch_q = processor.process_queries([query]).to(model.device)
        with torch.no_grad():
            q_emb = model(**batch_q).cpu().to(torch.float32)

        doc_embs = [e.to(torch.float32) for e in self.embeddings]
        scores = processor.score_multi_vector(q_emb, doc_embs)[0].tolist()
        best_per_page: dict[tuple[str, int], float] = defaultdict(lambda: float("-inf"))

        for entry, score in zip(self.meta, scores):
            if not include_artifacts and entry["kind"] != "page":
                continue
            key = (entry["doc_id"], entry["page_no"])
            if score > best_per_page[key]:
                best_per_page[key] = float(score)

        ranked = sorted(best_per_page.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(doc_id, page_no, score) for (doc_id, page_no), score in ranked]