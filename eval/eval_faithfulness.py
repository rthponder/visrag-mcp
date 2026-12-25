from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from openai import OpenAI

from src.retrieval.hybrid import HybridRetriever
from src.vlm.client import VLMClient

JUDGE_PROMPT = """You are a strict technical evaluator.
Given a question, expected key facts, and a model's grounded answer with citations, return valid JSON:
{
  "factually_correct": true or false,
  "citation_faithful": true or false,
  "reason": "one short sentence"
}
Mark factually_correct=true only if the answer captures the expected key facts without contradicting them.
Mark citation_faithful=true only if the cited justification directly supports the answer."""


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def judge_answer(client: OpenAI, model: str, row: dict, ans_dict: dict) -> dict:
    user_msg = json.dumps(
        {
            "question": row["query"],
            "expected_key_facts": row["key_facts"],
            "model_answer": ans_dict["answer"],
            "citations": ans_dict["citations"],
        },
        indent=2,
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=200,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content or "{}")


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    golden = load_golden(Path("eval/golden_set.jsonl"))[:limit]

    retriever = HybridRetriever()
    retriever.load_index()
    vlm = VLMClient()
    judge_model = os.environ.get("JUDGE_MODEL", vlm.model)

    records: list[dict] = []
    page_hits = 0
    bbox_valid = 0
    bbox_total = 0
    fact_ok = 0
    cite_ok = 0

    for i, row in enumerate(golden, start=1):
        hits = retriever.search(row["query"], top_k=3, mode="hybrid")
        ans = vlm.answer(row["query"], hits, max_images=3)
        ans_dict = ans.model_dump()

        cited_expected = any(
            c.doc_id.startswith(row["doc_prefix"]) and c.page_no in row["expected_pages"]
            for c in ans.citations
        )
        page_hits += int(cited_expected)

        for c in ans.citations:
            if c.artifact_id:
                bbox_total += 1
                if c.bbox is not None:
                    bbox_valid += 1

        verdict = judge_answer(vlm.client, judge_model, row, ans_dict)
        fact_ok += int(bool(verdict.get("factually_correct")))
        cite_ok += int(bool(verdict.get("citation_faithful")))

        records.append(
            {
                "id": row["id"],
                "query_type": row["query_type"],
                "query": row["query"],
                "cited_expected_page": cited_expected,
                "verdict": verdict,
                "answer": ans_dict["answer"],
                "citations": ans_dict["citations"],
                "latency_ms": ans.latency_ms,
            }
        )
        print(
            f"[{i}/{len(golden)}] {row['id']} ({row['query_type']}) "
            f"page={cited_expected} fact={verdict.get('factually_correct')} "
            f"cite={verdict.get('citation_faithful')} ({ans.latency_ms} ms)"
        )

    n = len(golden)
    summary = {
        "num_evaluated": n,
        "citation_page_accuracy": round(page_hits / n, 4),
        "factual_accuracy": round(fact_ok / n, 4),
        "citation_faithfulness": round(cite_ok / n, 4),
        "valid_bbox_rate": round(bbox_valid / bbox_total, 4) if bbox_total else 1.0,
        "records": records,
    }
    out_path = Path("benchmarks/faithfulness_eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print("\nSummary:", json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()