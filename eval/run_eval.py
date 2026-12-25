from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from src.retrieval.hybrid import HybridRetriever

CONFIGS = [
    ("text_only", "text", False),
    ("visual_pages", "visual", False),
    ("visual_plus_crops", "visual", True),
    ("hybrid_pages", "hybrid", False),
    ("hybrid_plus_crops", "hybrid", True),
]


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def page_hit(hits, doc_prefix: str, expected_pages: list[int]) -> bool:
    for h in hits:
        if h.doc_id.startswith(doc_prefix) and h.page_no in expected_pages:
            return True
    return False


def main() -> None:
    golden = load_golden(Path("eval/golden_set.jsonl"))
    retriever = HybridRetriever()
    retriever.load_index()

    summary: dict[str, dict] = {}
    for name, mode, include_artifacts in CONFIGS:
        by_type: dict[str, list[int]] = defaultdict(list)
        all_hits: list[int] = []
        for row in golden:
            hits = retriever.search(
                row["query"],
                top_k=5,
                mode=mode,  # type: ignore[arg-type]
                include_artifacts=include_artifacts,
            )
            ok = int(page_hit(hits, row["doc_prefix"], row["expected_pages"]))
            by_type[row["query_type"]].append(ok)
            all_hits.append(ok)

        summary[name] = {
            "overall_r5": round(sum(all_hits) / len(all_hits), 4),
            "by_type": {
                qtype: round(sum(vals) / len(vals), 4)
                for qtype, vals in sorted(by_type.items())
            },
        }

    print(f"\n{'Config':<20} {'Overall':>8} {'Text':>8} {'Diagram':>8} {'Cross':>8}")
    for name, stats in summary.items():
        bt = stats["by_type"]
        print(
            f"{name:<20} {stats['overall_r5']:>8.2%} "
            f"{bt.get('text', 0):>8.2%} "
            f"{bt.get('diagram', 0):>8.2%} "
            f"{bt.get('cross_modal', 0):>8.2%}"
        )

    out_path = Path("benchmarks/retrieval_eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()