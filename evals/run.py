"""Measure search quality. Settings are tuned on dev.json only, test.json checks them."""

import json
import sys
from pathlib import Path

from docs_mcp.chunking import load_folder
from docs_mcp.search import SearchIndex, fastembed_functions

ROOT = Path(__file__).parent.parent
MIN_HIT_RATE = 0.85


def evaluate(index: SearchIndex, questions: list[dict], mode: str) -> dict:
    first, top3, reciprocal, misses = 0, 0, 0.0, []
    for item in questions:
        sources = [hit.chunk.source for hit in index.search(item["question"], 3, mode)]
        if item["expected"] in sources:
            position = sources.index(item["expected"]) + 1
            first += position == 1
            top3 += 1
            reciprocal += 1 / position
        else:
            misses.append(f"{item['question']} -> {sources}")
    total = len(questions)
    return {
        "hit@1": first / total,
        "hit@3": top3 / total,
        "mrr": reciprocal / total,
        "misses": misses,
    }


def report(index: SearchIndex, name: str) -> float:
    questions = json.loads((ROOT / f"evals/{name}.json").read_text(encoding="utf-8"))
    answerable = [q for q in questions if q["expected"]]
    unanswerable = [q for q in questions if not q["expected"]]

    print(f"\n{name}: {len(answerable)} questions with an answer")
    print("mode      hit@1  hit@3  MRR")
    for mode in ("keyword", "vector", "hybrid"):
        result = evaluate(index, answerable, mode)
        print(f"{mode:<8}  {result['hit@1']:.2f}   {result['hit@3']:.2f}   {result['mrr']:.2f}")
    for miss in result["misses"]:
        print("  missed:", miss)

    answered = [q["question"] for q in unanswerable if index.search(q["question"])]
    print(f"out of scope, refused: {len(unanswerable) - len(answered)} of {len(unanswerable)}")
    for question in answered:
        print("  not refused:", question)
    return result["hit@3"]


def main() -> None:
    index = SearchIndex(load_folder(ROOT / "docs"), *fastembed_functions())
    worst = min(report(index, name) for name in ("dev", "test"))
    if worst < MIN_HIT_RATE:
        sys.exit(f"hybrid hit@3 is below {MIN_HIT_RATE}")


if __name__ == "__main__":
    main()
