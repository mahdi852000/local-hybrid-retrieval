from time import perf_counter

from src.models.document import Document
from src.models.benchmark_query import BenchmarkQuery
from src.models.generation_evaluation_result import (
    GenerationEvaluationResult
)
from src.evaluation.faithfulness_evaluator import (
    FaithfulnessEvaluator
)

from src.rag.rag_pipeline import RAGPipeline
from src.retrieval.retrieval_pipeline import RetrievalMode

from src.evaluation.generation_metrics import (
    extract_citations,
    citation_validity,
    citation_relevance
)


class GenerationEvaluator:

    def __init__(
            self,
            pipeline: RAGPipeline,
            document_map: dict[str, Document],
            faithfulness_evaluator: FaithfulnessEvaluator | None = None
    ):
        self.pipeline = pipeline
        self.document_map = document_map
        self.faithfulness_evaluator = faithfulness_evaluator

    def evaluate_query(
        self,
        query: BenchmarkQuery,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5
    ) -> GenerationEvaluationResult:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        start = perf_counter()

        result = self.pipeline.answer(
            query=query.query,
            document_map=self.document_map,
            mode=mode,
            top_k=top_k
        )

        latency_ms = (perf_counter() - start) * 1000

        retrieved_ids = [
            source.chunk.id
            for source in result.sources
        ]

        faithfulness = None
        judge_latency_ms = None

        if self.faithfulness_evaluator is not None:
            judge_start = perf_counter()

            faithfulness = self.faithfulness_evaluator.evaluate(
                answer=result.answer,
                context=result.context
            )

            judge_latency_ms = (
                                       perf_counter() - judge_start
                               ) * 1000

        return GenerationEvaluationResult(
            query_id=query.id,
            query=query.query,
            category=query.category,
            retrieval_method=mode,
            top_k=top_k,

            answer=result.answer,
            context=result.context,

            citation_count=len(
                extract_citations(result.answer)
            ),

            citation_validity=citation_validity(
                result.answer,
                len(retrieved_ids)
            ),

            citation_relevance=citation_relevance(
                result.answer,
                retrieved_ids,
                query.relevant_ids
            ),

            rag_latency_ms=latency_ms,
            retrieved_ids=retrieved_ids,

            faithfulness=faithfulness,
            judge_latency_ms=judge_latency_ms
        )