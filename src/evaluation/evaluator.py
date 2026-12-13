from collections import defaultdict
from statistics import mean
from time import perf_counter

from src.models.benchmark_query import BenchmarkQuery
from src.models.evaluation_result import EvaluationResult
from src.retrieval.retrieval_pipeline import (
    RetrievalPipeline,
    RetrievalMode
)
from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k
)


class Evaluator:

    def __init__(self, pipeline: RetrievalPipeline):
        self.pipeline = pipeline

    def evaluate_query(
        self,
        query: BenchmarkQuery,
        mode: RetrievalMode,
        top_k: int = 5
    ) -> EvaluationResult:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        start = perf_counter()

        results = self.pipeline.search(
            query.query,
            mode=mode,
            top_k=top_k
        )

        latency_ms = (perf_counter() - start) * 1000

        retrieved_ids = [
            result.chunk.id
            for result in results[:top_k]
        ]

        return EvaluationResult(
            query_id=query.id,
            category=query.category,
            retrieval_method=mode,
            top_k=top_k,
            precision=precision_at_k(
                retrieved_ids,
                query.relevant_ids,
                top_k
            ),
            recall=recall_at_k(
                retrieved_ids,
                query.relevant_ids,
                top_k
            ),
            reciprocal_rank=reciprocal_rank(
                retrieved_ids,
                query.relevant_ids
            ),
            ndcg=ndcg_at_k(
                retrieved_ids,
                query.relevance,
                top_k
            ),
            latency_ms=latency_ms,
            retrieved_ids=retrieved_ids
        )

    def evaluate(
        self,
        queries: list[BenchmarkQuery],
        modes: list[RetrievalMode] | None = None,
        top_k: int = 5
    ) -> list[EvaluationResult]:

        if not queries:
            raise ValueError("Queries must not be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if modes is None:
            modes = [
                "bm25",
                "semantic",
                "hybrid",
                "reranked"
            ]

        if not modes:
            raise ValueError("Modes must not be empty")

        return [
            self.evaluate_query(query, mode, top_k)
            for mode in modes
            for query in queries
        ]

    @staticmethod
    def aggregate(
        results: list[EvaluationResult],
        by_category: bool = False
    ) -> list[dict]:

        groups = defaultdict(list)

        for result in results:
            key = (
                result.retrieval_method,
                result.top_k,
                result.category if by_category else "all"
            )

            groups[key].append(result)

        summaries = []

        for (method, top_k, category), group in groups.items():

            summaries.append({
                "retrieval_method": method,
                "top_k": top_k,
                "category": category,
                "query_count": len(group),
                "precision": mean(
                    r.precision for r in group
                ),
                "recall": mean(
                    r.recall for r in group
                ),
                "mrr": mean(
                    r.reciprocal_rank for r in group
                ),
                "ndcg": mean(
                    r.ndcg for r in group
                ),
                "mean_latency_ms": mean(
                    r.latency_ms for r in group
                )
            })

        return summaries