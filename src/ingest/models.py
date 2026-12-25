from typing import Literal
from pydantic import BaseModel, Field


class BBox(BaseModel):
    """Normalized [0, 1] top-left bounding box coordinates."""

    x0: float = Field(ge=0.0, le=1.0)
    y0: float = Field(ge=0.0, le=1.0)
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)


class VisualArtifact(BaseModel):
    artifact_id: str
    doc_id: str
    page_no: int
    kind: Literal["figure", "table"]
    image_path: str
    bbox: BBox
    caption: str = ""
    markdown: str = ""  # populated for tables


class TextChunk(BaseModel):
    chunk_id: str
    doc_id: str
    page_no: int
    text: str


class PageRecord(BaseModel):
    page_no: int
    image_path: str
    width: int
    height: int


class DocumentManifest(BaseModel):
    doc_id: str
    source_pdf: str
    num_pages: int
    pages: list[PageRecord]
    chunks: list[TextChunk]
    artifacts: list[VisualArtifact]