"""Compare ranking methods on a small hand-labelled query set."""
import json

from app.loader import DATA_DIR, load_engine


def reciprocal_rank(ranked: list[int], relevant: set[int]) -> float:
    return next((1 / i for i, doc_id in enumerate(ranked, 1) if doc_id in relevant), 0.0)


def recall_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def main() -> None:
    engine = load_engine()
    queries = json.loads((DATA_DIR / "queries.json").read_text(encoding="utf-8"))
    print(f"{'method':<8}{'MRR':>8}{'Recall@3':>10}")
    for method in ("tfidf", "bm25"):
        mrr = recall = 0.0
        for item in queries:
            ranked = [r.document.id for r in engine.search(item["query"], method, top_k=10)]
            relevant = set(item["relevant"])
            mrr += reciprocal_rank(ranked, relevant)
            recall += recall_at_k(ranked, relevant, k=3)
        print(f"{method:<8}{mrr / len(queries):>8.3f}{recall / len(queries):>10.3f}")


if __name__ == "__main__":
    main()
