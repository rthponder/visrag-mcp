# visrag-mcp

`visrag-mcp` is a self-hosted document search and question-answering tool built for technical PDFs such as research papers, system design documents, and hardware manuals.

Most document search tools only read the plain text inside a PDF. When a question depends on a diagram, chart, or multi-column table, text-only tools often miss the right page or guess the answer. `visrag-mcp` reads both the text and the actual page images, finds the exact pages and figures that matter, and returns an answer with page numbers and figure coordinates so you can verify every claim yourself.

It also runs as a Model Context Protocol (MCP) server. MCP is a standard way to connect external tools to desktop AI apps and coding assistants (such as Cursor or Claude Desktop), allowing those apps to search your PDFs directly.

## How It Works

The project is split into four straightforward steps:

1. **PDF Preparation (`src/ingest/`)**: Each PDF page is saved as an image using `PyMuPDF`. `Docling` then reads the page layout, extracts the text and tables in the right reading order, and crops out every detected figure and table along with its exact position (bounding box) on the page.
2. **Two-Way Search (`src/retrieval/`)**: Every document is indexed in two ways:
   - **Text search**: Combines keyword matching (`BM25`) with meaning-based text embeddings (`BAAI/bge-small-en-v1.5`) so exact technical terms and general phrasing both work.
   - **Visual search**: Uses a vision-language retrieval model (`vidore/colqwen2-v1.0`) to index the page images and cropped figures directly, allowing search queries to match diagrams without relying on text extraction.
   - **Combined ranking**: Merges the text and visual results into one ranked list using Reciprocal Rank Fusion (RRF), tuned so a strong match in either text or visuals is not drowned out by weaker overlaps.
3. **Grounded Answering (`src/vlm/`)**: The top matching page images and text excerpts are sent to an open-weight vision-language model (a model that can read both text and images). The model returns a structured JSON answer containing the response, the exact page number, the figure identifier, the normalised bounding box on the page, and a short justification.
4. **MCP Server (`src/mcp/server.py`)**: Wraps the pipeline into three callable tools (`ingest_document`, `search_multimodal`, and `answer_with_citations`) using the official Python MCP SDK.

## Repository Layout

```text
visrag-mcp/
├── src/
│   ├── ingest/        PDF rendering, layout parsing, figure cropping, and batch ingestion
│   ├── retrieval/     Text search (BM25 + dense), visual search (ColQwen2), and hybrid fusion
│   ├── vlm/           OpenAI-compatible client for Ollama or vLLM with structured citations
│   └── mcp/           MCP server exposing the three document tools
├── deploy/            Optional Modal deployment script for serving vLLM on a cloud GPU
├── eval/              30-query test set, retrieval comparison, citation check, and speed benchmark
└── benchmarks/        Saved JSON results from the evaluation scripts
```

## Measured Results

All numbers below were measured on a collection of five public research papers (Attention Is All You Need, ResNet, LoRA, vLLM, and ColPali), covering 197 indexed visual items (full pages, cropped figures, and tables).

### 1. Retrieval Accuracy (Recall@5 across 30 queries)

Recall@5 measures how often the correct page appears inside the top 5 search results. The 30 test questions are split evenly into 10 text questions, 10 diagram questions, and 10 cross-modal questions (tables and figures paired with text).

| Search Mode | Overall | Text | Diagram | Cross-Modal |
| --- | ---: | ---: | ---: | ---: |
| Text only (BM25 + dense) | 90.00% | 100.00% | 80.00% | 90.00% |
| Visual only (full pages) | 93.33% | 100.00% | 90.00% | 90.00% |
| Visual only (pages + cropped figures) | 90.00% | 80.00% | 90.00% | 100.00% |
| Hybrid (full pages only) | 90.00% | 100.00% | 80.00% | 90.00% |
| **Hybrid (pages + cropped figures)** | **96.67%** | **100.00%** | **90.00%** | **100.00%** |

Combining text search with visual search over both full pages and cropped figures achieved 29 out of 30 correct retrievals, improving diagram and cross-modal recall by 10 percentage points over text-only search.

### 2. Answer Grounding and Citation Check (15 queries)

Evaluated locally with `qwen2.5vl:7b` over 15 test queries (`benchmarks/faithfulness_eval.json`):

| Metric | Result | What It Measures |
| --- | ---: | --- |
| Citation faithfulness | 93.33% | Whether the cited visual or text evidence supports the written answer |
| Valid bounding-box rate | 92.86% | Whether cited figures resolve to valid coordinates on the page |
| Citation page accuracy | 80.00% | Whether the answer cites the exact expected page number |
| Factual accuracy | 80.00% | Whether the answer captures the expected key facts |

### 3. Local Inference Speed

Measured with `eval/bench_vllm.py` using `qwen2.5vl:7b` on an Apple M1 Pro (single request at a time, streaming responses):

- Median time to first token (TTFT): **259.5 ms**
- 95th-percentile total response time: **4,062.2 ms**
- Average generation speed: **24.25 tokens/sec**

The same benchmark script (`eval/bench_vllm.py`) and `deploy/modal_vllm.py` can be pointed at a self-hosted `vLLM` server on an NVIDIA GPU to compare unquantised, quantised, and prefix-cached serving configurations.

## Getting Started

### Requirements

- Python 3.11 or newer
- `uv` for managing Python packages
- Either `Ollama` (for running a vision model locally on macOS or Linux) or an OpenAI-compatible `vLLM` endpoint on a GPU

### 1. Install Dependencies

```bash
git clone [https://github.com/rthponder/visrag-mcp.git](https://github.com/rthponder/visrag-mcp.git)
cd visrag-mcp
uv sync
```

### 2. Add and Index PDFs

Place any PDF files into `data/pdfs/`, then parse and index them:

```bash
uv run python -m src.ingest.batch
uv run python -m src.retrieval.hybrid index
```

### 3. Start a Local Vision Model (Ollama)

In one terminal window, start Ollama with a 16,384-token context window so multiple page images fit comfortably:

```bash
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

In a second terminal window, download the vision model and run a test question:

```bash
ollama pull qwen2.5vl:7b
export VLLM_BASE_URL="http://localhost:11434/v1"
export VLLM_MODEL="qwen2.5vl:7b"
uv run python -m src.vlm.client "In Figure 1 of Attention Is All You Need, what block sits directly above Multi-Head Attention?"
```

### 4. Launch the MCP Server

You can test all three MCP tools in your browser using the MCP Inspector:

```bash
PYTHONPATH=. uv run mcp dev src/mcp/server.py
```

### 5. Run the Evaluations

```bash
PYTHONPATH=. uv run python eval/run_eval.py
PYTHONPATH=. uv run python eval/eval_faithfulness.py 15
PYTHONPATH=. uv run python eval/bench_vllm.py local_ollama 1 3
```

## Notes and Current Limitations

- **Apple Silicon precision**: During testing on Apple Silicon (MPS), running `ColQwen2` in `bfloat16` or `float16` produced `NaN` values and caused silent ranking failures. The visual retriever automatically uses `float32` on MPS and `bfloat16` on NVIDIA CUDA GPUs, with a fail-fast `NaN` check during indexing.
- **Scope**: This is a single-user local v1 build. It does not include multi-user authentication, web scraping, or custom model training.

## Licence

MIT