from unittest.mock import Mock

import pytest

from src.models.chunk import Chunk
from src.models.search_result import SearchResult
from src.models.benchmark_query import BenchmarkQuery
from src.retrieval.retrieval_pipeline import RetrievalPipeline
from src.evaluation.evaluator import Evaluator


@pytest.fixture
def query():
    return BenchmarkQuery(
        id="q01",
        query="What is OPC UA?",
        category="lexical",
        relevance={"c01": 3, "c02": 2}
    )


@pytest.fixture
def pipeline():
    pipeline = Mock(spec=RetrievalPipeline)

    pipeline.search.return_value = [
        SearchResult(
            chunk=Chunk(
                id=chunk_id,
                document_id="doc-1",
                text=f"Sample text {chunk_id}",
                page_number=1,
                chunk_index=i
            ),
            score=1.0 / (i + 1),
            rank=i + 1,
            retrieval_method="hybrid"
        )
        for i, chunk_id in enumerate(
            ["c03", "c01", "c02"]
        )
    ]

    return pipeline


@pytest.fixture
def evaluator(pipeline):
    return Evaluator(pipeline)


def test_evaluate_query(evaluator, pipeline, query):
    result = evaluator.evaluate_query(
        query,
        mode="hybrid",
        top_k=3
    )

    assert result.query_id == "q01"
    assert result.category == "lexical"
    assert result.retrieval_method == "hybrid"
    assert result.top_k == 3

    assert result.precision == pytest.approx(2 / 3)
    assert result.recall == pytest.approx(1.0)
    assert result.reciprocal_rank == pytest.approx(0.5)

    assert result.ndcg == pytest.approx(
        (7 / 1.584962500721156 + 3 / 2)
        / (7 + 3 / 1.584962500721156)
    )

    assert result.latency_ms >= 0
    assert result.retrieved_ids == ["c03", "c01", "c02"]

    pipeline.search.assert_called_once_with(
        query.query,
        mode="hybrid",
        top_k=3
    )


def test_evaluate_all_modes(evaluator, query):
    results = evaluator.evaluate([query], top_k=3)

    assert len(results) == 4

    assert {
        result.retrieval_method
        for result in results
    } == {
        "bm25",
        "semantic",
        "hybrid",
        "reranked"
    }


def test_evaluate_selected_modes(evaluator, query):
    results = evaluator.evaluate(
        [query],
        modes=["bm25", "hybrid"],
        top_k=3
    )

    assert len(results) == 2

    assert [
        result.retrieval_method
        for result in results
    ] == ["bm25", "hybrid"]


def test_aggregate(evaluator, query):
    results = evaluator.evaluate(
        [query],
        modes=["hybrid"],
        top_k=3
    )

    summaries = evaluator.aggregate(results)

    assert len(summaries) == 1

    summary = summaries[0]

    assert summary["retrieval_method"] == "hybrid"
    assert summary["category"] == "all"
    assert summary["query_count"] == 1
    assert summary["precision"] == pytest.approx(2 / 3)
    assert summary["recall"] == pytest.approx(1.0)
    assert summary["mrr"] == pytest.approx(0.5)


def test_aggregate_by_category(evaluator, query):
    second_query = BenchmarkQuery(
        id="q02",
        query="Industrial communication",
        category="semantic",
        relevance={"c01": 3}
    )

    results = evaluator.evaluate(
        [query, second_query],
        modes=["hybrid"],
        top_k=3
    )

    summaries = evaluator.aggregate(
        results,
        by_category=True
    )

    assert len(summaries) == 2

    assert {
        summary["category"]
        for summary in summaries
    } == {"lexical", "semantic"}


def test_aggregate_multiple_queries(evaluator, query):
    second_query = BenchmarkQuery(
        id="q02",
        query="Another query",
        category="lexical",
        relevance={"c03": 3}
    )

    results = evaluator.evaluate(
        [query, second_query],
        modes=["hybrid"],
        top_k=3
    )

    summary = evaluator.aggregate(results)[0]

    assert summary["query_count"] == 2
    assert summary["precision"] == pytest.approx(0.5)
    assert summary["recall"] == pytest.approx(1.0)
    assert summary["mrr"] == pytest.approx(0.75)


def test_empty_search_results(evaluator, pipeline, query):
    pipeline.search.return_value = []

    result = evaluator.evaluate_query(
        query,
        mode="hybrid"
    )

    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.reciprocal_rank == 0.0
    assert result.ndcg == 0.0
    assert result.retrieved_ids == []


def test_empty_queries(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate([])


def test_empty_modes(evaluator, query):
    with pytest.raises(ValueError):
        evaluator.evaluate([query], modes=[])


def test_invalid_top_k(evaluator, query):
    with pytest.raises(ValueError):
        evaluator.evaluate([query], top_k=0)


def test_empty_aggregation(evaluator):
    assert evaluator.aggregate([]) == []