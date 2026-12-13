import csv
import json

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from src.evaluation.benchmark_loader import BenchmarkLoader
from src.evaluation.evaluator import Evaluator
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.embedding_service import EmbeddingService
from src.retrieval.semantic_retriever import SemanticRetriever
from src.retrieval.reciprocal_rank_fusion import ReciprocalRankFusion
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.retrieval_pipeline import RetrievalPipeline
from src.reranking.cross_encoder_reranker import CrossEncoderReranker


BENCHMARK_DIR = Path("data/benchmarks")
OUTPUT_DIR = BENCHMARK_DIR / "results"

TOP_K_VALUES = [1, 3, 5]


def save_json(path: Path, data) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def print_summary(summaries: list[dict]) -> None:

    print(
        f"{'Method':<12}"
        f"{'K':>4}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'MRR':>10}"
        f"{'nDCG':>10}"
        f"{'Latency(ms)':>15}"
    )

    print("-" * 73)

    for row in summaries:
        print(
            f"{row['retrieval_method']:<12}"
            f"{row['top_k']:>4}"
            f"{row['precision']:>12.4f}"
            f"{row['recall']:>10.4f}"
            f"{row['mrr']:>10.4f}"
            f"{row['ndcg']:>10.4f}"
            f"{row['mean_latency_ms']:>15.2f}"
        )


def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    loader = BenchmarkLoader()

    chunks = loader.load_corpus(
        BENCHMARK_DIR / "corpus.json"
    )

    queries = loader.load_queries(
        BENCHMARK_DIR / "queries.json",
        chunks
    )

    print(f"Corpus size: {len(chunks)}")
    print(f"Benchmark queries: {len(queries)}")

    print("\nLoading models...")

    start = perf_counter()

    pipeline = RetrievalPipeline(
        hybrid_retriever=HybridRetriever(
            bm25_retriever=BM25Retriever(),
            semantic_retriever=SemanticRetriever(
                EmbeddingService()
            ),
            fusion=ReciprocalRankFusion()
        ),
        reranker=CrossEncoderReranker()
    )

    model_loading_seconds = perf_counter() - start

    print("\nBuilding index...")

    start = perf_counter()

    pipeline.build_index(chunks)

    indexing_seconds = perf_counter() - start

    print("\nWarming up retrieval methods...")

    for mode in ["bm25", "semantic", "hybrid", "reranked"]:
        pipeline.search(
            "Document retrieval",
            mode=mode,
            top_k=5
        )

    evaluator = Evaluator(pipeline)

    all_results = []

    for top_k in TOP_K_VALUES:

        print(f"\nRunning benchmark at K={top_k}...")

        results = evaluator.evaluate(
            queries,
            top_k=top_k
        )

        all_results.extend(results)

    overall = evaluator.aggregate(all_results)

    by_category = evaluator.aggregate(
        all_results,
        by_category=True
    )

    metadata = {
        "corpus_size": len(chunks),
        "query_count": len(queries),
        "top_k_values": TOP_K_VALUES,
        "total_evaluations": len(all_results),
        "model_loading_seconds": model_loading_seconds,
        "indexing_seconds": indexing_seconds
    }

    save_json(
        OUTPUT_DIR / "metadata.json",
        metadata
    )

    save_json(
        OUTPUT_DIR / "detailed_results.json",
        [asdict(result) for result in all_results]
    )

    save_json(
        OUTPUT_DIR / "overall_results.json",
        overall
    )

    save_csv(
        OUTPUT_DIR / "overall_results.csv",
        overall
    )

    save_json(
        OUTPUT_DIR / "category_results.json",
        by_category
    )

    save_csv(
        OUTPUT_DIR / "category_results.csv",
        by_category
    )

    print("\nOverall Benchmark Results\n")

    print_summary(overall)

    print(f"\nTotal evaluations: {len(all_results)}")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()