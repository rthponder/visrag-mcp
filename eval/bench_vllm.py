from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI

from src.retrieval.hybrid import HybridRetriever
from src.vlm.client import SYSTEM_PROMPT, encode_image_b64


async def run_one(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict],
) -> dict:
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    output_tokens = 0

    stream = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=256,
        stream=True,
        stream_options={"include_usage": True},
    )
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content and ttft_ms is None:
            ttft_ms = (time.perf_counter() - t0) * 1000
        if getattr(chunk, "usage", None) and chunk.usage.completion_tokens:
            output_tokens = chunk.usage.completion_tokens

    total_ms = (time.perf_counter() - t0) * 1000
    ttft_ms = ttft_ms or total_ms
    decode_s = max((total_ms - ttft_ms) / 1000, 1e-3)
    tps = output_tokens / decode_s if output_tokens else 0.0
    return {
        "ttft_ms": round(ttft_ms, 1),
        "total_ms": round(total_ms, 1),
        "output_tokens": output_tokens,
        "tokens_per_sec": round(tps, 2),
    }


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((p / 100) * (len(ordered) - 1))))
    return round(ordered[idx], 1)


async def benchmark(tag: str, concurrency: int = 1, num_requests: int = 6) -> None:
    base_url = os.environ["VLLM_BASE_URL"].rstrip("/")
    api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
    model = os.environ.get("VLLM_MODEL", "qwen2.5vl:7b")

    retriever = HybridRetriever()
    retriever.load_index()
    hits = retriever.search(
        "In Figure 1 of Attention Is All You Need, what block sits directly above Multi-Head Attention?",
        top_k=2,
        mode="hybrid",
    )

    # Shared visual prefix (tests prefix caching when repeated across queries)
    prefix_content: list[dict] = []
    for hit in hits:
        b64 = encode_image_b64(hit.page_image_path)
        prefix_content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        )
        prefix_content.append({"type": "text", "text": "\n".join(hit.text_snippets[:1])})

    questions = [
        "What block sits directly above Multi-Head Attention in Figure 1?",
        "How many layers are in the encoder stack in Figure 1?",
        "What feeds into the Add & Norm layer alongside Multi-Head Attention?",
        "What layer sits between the decoder output and output probabilities?",
        "Does the decoder contain Masked Multi-Head Attention?",
        "What positional signal is added to the input embeddings?",
    ]

    client = AsyncOpenAI(base_url=base_url, api_key=api_key)
    sem = asyncio.Semaphore(concurrency)

    async def worker(q: str) -> dict:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prefix_content + [{"type": "text", "text": f"Question: {q}"}]},
        ]
        async with sem:
            return await run_one(client, model, msgs)

    # Warmup 1 request
    await worker(questions[0])

    selected = [questions[i % len(questions)] for i in range(num_requests)]
    t_wall = time.perf_counter()
    results = await asyncio.gather(*(worker(q) for q in selected))
    wall_s = time.perf_counter() - t_wall

    ttfts = [r["ttft_ms"] for r in results]
    totals = [r["total_ms"] for r in results]
    tps_vals = [r["tokens_per_sec"] for r in results if r["tokens_per_sec"] > 0]

    report = {
        "tag": tag,
        "model": model,
        "concurrency": concurrency,
        "num_requests": num_requests,
        "wall_time_s": round(wall_s, 2),
        "ttft_p50_ms": round(statistics.median(ttfts), 1),
        "ttft_p95_ms": percentile(ttfts, 95),
        "latency_p50_ms": round(statistics.median(totals), 1),
        "latency_p95_ms": percentile(totals, 95),
        "mean_tokens_per_sec": round(statistics.mean(tps_vals), 2) if tps_vals else 0.0,
        "runs": results,
    }

    out_path = Path(f"benchmarks/vllm_bench_{tag}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "local_ollama"
    conc = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    n_req = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    asyncio.run(benchmark(tag=tag, concurrency=conc, num_requests=n_req))