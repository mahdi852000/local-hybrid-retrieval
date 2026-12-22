from unittest.mock import Mock

import pytest

from src.models.benchmark_query import BenchmarkQuery
from src.models.rag_result import RAGResult
from src.models.chunk import Chunk
from src.models.search_result import SearchResult

from src.rag.rag_pipeline import RAGPipeline
from src.evaluation.generation_evaluator import (
    GenerationEvaluator
)
from src.evaluation.faithfulness_evaluator import (
    FaithfulnessEvaluator
)

from src.models.faithfulness_result import (
    FaithfulnessResult,
    ClaimResult
)


def test_evaluate_query():

    pipeline = Mock(spec=RAGPipeline)

    chunk = Chunk(
        id="chunk-1",
        document_id="doc-1",
        text="OPC UA enables interoperability.",
        page_number=1,
        chunk_index=0
    )

    source = SearchResult(
        chunk=chunk,
        score=0.9,
        rank=1,
        retrieval_method="hybrid"
    )

    pipeline.answer.return_value = RAGResult(
        query="What is OPC UA?",
        answer="OPC UA enables interoperability [S1].",
        context="[S1] OPC UA enables interoperability.",
        sources=[source]
    )

    query = BenchmarkQuery(
        id="q1",
        query="What is OPC UA?",
        category="definition",
        relevance={"chunk-1": 3}
    )

    evaluator = GenerationEvaluator(
        pipeline=pipeline,
        document_map={}
    )

    result = evaluator.evaluate_query(query)

    assert result.query_id == "q1"
    assert result.citation_count == 1
    assert result.citation_validity == 1.0
    assert result.citation_relevance == 1.0
    assert result.retrieved_ids == ["chunk-1"]
    assert result.rag_latency_ms >= 0

    pipeline.answer.assert_called_once_with(
        query=query.query,
        document_map={},
        mode="hybrid",
        top_k=5
    )


def test_invalid_top_k():

    pipeline = Mock(spec=RAGPipeline)

    evaluator = GenerationEvaluator(
        pipeline=pipeline,
        document_map={}
    )

    query = BenchmarkQuery(
        id="q1",
        query="What is OPC UA?",
        category="definition",
        relevance={}
    )

    with pytest.raises(ValueError):

        evaluator.evaluate_query(
            query=query,
            top_k=0
        )

    pipeline.answer.assert_not_called()

def test_evaluate_with_faithfulness():
        pipeline = Mock(spec=RAGPipeline)
        judge = Mock(spec=FaithfulnessEvaluator)

        pipeline.answer.return_value = RAGResult(
            query="What is OPC UA?",
            answer="OPC UA enables interoperability.",
            context="OPC UA enables interoperability.",
            sources=[]
        )

        judge.evaluate.return_value = FaithfulnessResult(
            claims=[
                ClaimResult(
                    claim="OPC UA enables interoperability.",
                    supported=True,
                    evidence="OPC UA enables interoperability."
                )
            ]
        )

        evaluator = GenerationEvaluator(
            pipeline=pipeline,
            document_map={},
            faithfulness_evaluator=judge
        )

        query = BenchmarkQuery(
            id="q1",
            query="What is OPC UA?",
            category="definition",
            relevance={}
        )

        result = evaluator.evaluate_query(query)

        assert result.faithfulness.score == 1.0
        assert result.judge_latency_ms >= 0

        judge.evaluate.assert_called_once_with(
            answer="OPC UA enables interoperability.",
            context="OPC UA enables interoperability."
        )