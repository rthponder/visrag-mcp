from pathlib import Path
from src.ingest.parser import parse_pdf


def main() -> None:
    pdfs = sorted(Path("data/pdfs").glob("*.pdf"))
    for pdf in pdfs:
        print(f"Parsing {pdf.name}...")
        manifest = parse_pdf(pdf)
        print(
            f"  -> {manifest.doc_id}: {manifest.num_pages} pages, "
            f"{len(manifest.chunks)} chunks, {len(manifest.artifacts)} artifacts"
        )


if __name__ == "__main__":
    main()