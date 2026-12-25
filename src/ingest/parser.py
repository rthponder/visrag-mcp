from __future__ import annotations

import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import fitz  # PyMuPDF
from docling.document_converter import DocumentConverter
from docling_core.types.doc import PictureItem, TableItem, TextItem
from PIL import Image

from src.ingest.models import (
    BBox,
    DocumentManifest,
    PageRecord,
    TextChunk,
    VisualArtifact,
)


def make_doc_id(pdf_path: Path) -> str:
    stem = pdf_path.stem.lower().replace(" ", "_")
    short_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:8]
    return f"{stem}_{short_hash}"


def render_pages(pdf_path: Path, pages_dir: Path, dpi: int = 150) -> list[PageRecord]:
    pages_dir.mkdir(parents=True, exist_ok=True)
    records: list[PageRecord] = []

    with fitz.open(pdf_path) as pdf:
        for idx, page in enumerate(pdf, start=1):
            pix = page.get_pixmap(dpi=dpi)
            img_path = pages_dir / f"page_{idx:03d}.png"
            pix.save(str(img_path))
            records.append(
                PageRecord(
                    page_no=idx,
                    image_path=str(img_path),
                    width=pix.width,
                    height=pix.height,
                )
            )
    return records


def normalize_bbox(prov, page_width: float, page_height: float) -> BBox:
    tl = prov.bbox.to_top_left_origin(page_height=page_height)
    x0 = max(0.0, min(1.0, tl.l / page_width))
    y0 = max(0.0, min(1.0, tl.t / page_height))
    x1 = max(0.0, min(1.0, tl.r / page_width))
    y1 = max(0.0, min(1.0, tl.b / page_height))
    if y0 > y1:
        y0, y1 = y1, y0
    if x0 > x1:
        x0, x1 = x1, x0
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def crop_artifact(page_img: Image.Image, bbox: BBox, out_path: Path, pad: int = 8) -> None:
    w, h = page_img.size
    left = max(0, int(bbox.x0 * w) - pad)
    top = max(0, int(bbox.y0 * h) - pad)
    right = min(w, int(bbox.x1 * w) + pad)
    bottom = min(h, int(bbox.y1 * h) + pad)
    if right > left and bottom > top:
        page_img.crop((left, top, right, bottom)).save(out_path)


def chunk_text(text: str, max_words: int = 350, overlap: int = 50) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    step = max(1, max_words - overlap)
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + max_words]).strip()
        if piece:
            chunks.append(piece)
        if start + max_words >= len(words):
            break
    return chunks


def parse_pdf(pdf_path: str | Path, output_root: str | Path = "data/processed") -> DocumentManifest:
    pdf_path = Path(pdf_path)
    doc_id = make_doc_id(pdf_path)
    doc_dir = Path(output_root) / doc_id
    pages_dir = doc_dir / "pages"
    figures_dir = doc_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Render all PDF pages to PNGs
    page_records = render_pages(pdf_path, pages_dir, dpi=150)
    page_images = {p.page_no: Image.open(p.image_path) for p in page_records}

    # 2. Parse structure, tables, and figures with Docling
    converter = DocumentConverter()
    dl_doc = converter.convert(str(pdf_path)).document

    page_texts: dict[int, list[str]] = defaultdict(list)
    artifacts: list[VisualArtifact] = []
    fig_counter = 0
    tbl_counter = 0

    for item, _level in dl_doc.iterate_items():
        if not getattr(item, "prov", None):
            continue
        prov = item.prov[0]
        page_no = prov.page_no
        page_meta = dl_doc.pages.get(page_no)
        if page_meta is None or page_no not in page_images:
            continue

        if isinstance(item, TextItem) and item.text.strip():
            page_texts[page_no].append(item.text.strip())

        elif isinstance(item, PictureItem):
            fig_counter += 1
            bbox = normalize_bbox(prov, page_meta.size.width, page_meta.size.height)
            artifact_id = f"{doc_id}_p{page_no}_fig{fig_counter}"
            out_path = figures_dir / f"{artifact_id}.png"
            crop_artifact(page_images[page_no], bbox, out_path)
            caption = item.caption_text(dl_doc).strip() if hasattr(item, "caption_text") else ""
            artifacts.append(
                VisualArtifact(
                    artifact_id=artifact_id,
                    doc_id=doc_id,
                    page_no=page_no,
                    kind="figure",
                    image_path=str(out_path),
                    bbox=bbox,
                    caption=caption,
                )
            )
            if caption:
                page_texts[page_no].append(f"[Figure {fig_counter} Caption]: {caption}")

        elif isinstance(item, TableItem):
            tbl_counter += 1
            bbox = normalize_bbox(prov, page_meta.size.width, page_meta.size.height)
            artifact_id = f"{doc_id}_p{page_no}_tbl{tbl_counter}"
            out_path = figures_dir / f"{artifact_id}.png"
            crop_artifact(page_images[page_no], bbox, out_path)
            table_md = item.export_to_markdown(dl_doc) if hasattr(item, "export_to_markdown") else ""
            caption = item.caption_text(dl_doc).strip() if hasattr(item, "caption_text") else ""
            artifacts.append(
                VisualArtifact(
                    artifact_id=artifact_id,
                    doc_id=doc_id,
                    page_no=page_no,
                    kind="table",
                    image_path=str(out_path),
                    bbox=bbox,
                    caption=caption,
                    markdown=table_md,
                )
            )
            if table_md:
                page_texts[page_no].append(table_md)

    for img in page_images.values():
        img.close()

    # 3. Build page-grounded text chunks
    chunks: list[TextChunk] = []
    for page_no in sorted(page_texts):
        combined = "\n\n".join(page_texts[page_no])
        for i, text in enumerate(chunk_text(combined), start=1):
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}_p{page_no}_c{i}",
                    doc_id=doc_id,
                    page_no=page_no,
                    text=text,
                )
            )

    manifest = DocumentManifest(
        doc_id=doc_id,
        source_pdf=str(pdf_path),
        num_pages=len(page_records),
        pages=page_records,
        chunks=chunks,
        artifacts=artifacts,
    )
    (doc_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return manifest


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run python -m src.ingest.parser <path/to/file.pdf>")
        sys.exit(1)
    result = parse_pdf(sys.argv[1])
    print(
        f"Parsed {result.doc_id}: {result.num_pages} pages, "
        f"{len(result.chunks)} text chunks, {len(result.artifacts)} figures/tables."
    )