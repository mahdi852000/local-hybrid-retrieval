import pytest

from src.models.chunk import Chunk
from src.models.search_result import SearchResult
from src.reranking.cross_encoder_reranker import CrossEncoderReranker


@pytest.fixture(scope="module")
def reranker():
    return CrossEncoderReranker()


@pytest.fixture
def candidates():
    texts = [
        "Bananas are tropical fruits.",
        "Python is a programming language.",
        "OPC UA is an industrial communication standard."
    ]

    return [
        SearchResult(
            chunk=Chunk(
                id=f"chunk-{i}",
                document_id="doc-1",
                text=text,
                page_number=1,
                chunk_index=i
            ),
            score=1.0 / (i + 1),
            rank=i + 1,
            retrieval_method="hybrid"
        )
        for i, text in enumerate(texts)
    ]


def test_reranker_improves_ranking(reranker, candidates):
    results = reranker.rerank(
        "What is OPC UA?",
        candidates,
        top_k=3
    )

    assert len(results) == 3
    assert results[0].chunk.id == "chunk-2"
    assert results[0].rank == 1
    assert results[0].score >= results[1].score


def test_reranker_respects_top_k(reranker, candidates):
    results = reranker.rerank(
        "What is OPC UA?",
        candidates,
        top_k=1
    )

    assert len(results) == 1
    assert results[0].chunk.id == "chunk-2"


def test_reranker_metadata(reranker, candidates):
    results = reranker.rerank(
        "What is OPC UA?",
        candidates,
        top_k=3
    )

    assert [r.rank for r in results] == [1, 2, 3]

    assert all(
        r.retrieval_method == "reranked"
        for r in results
    )

    assert all(
        r.chunk.document_id == "doc-1"
        and r.chunk.page_number == 1
        for r in results
    )

    assert {r.chunk.id for r in results} == {
        r.chunk.id for r in candidates
    }


def test_reranker_empty_candidates(reranker):
    assert reranker.rerank("OPC UA", []) == []


def test_reranker_empty_query(reranker, candidates):
    assert reranker.rerank("   ", candidates) == []


def test_reranker_invalid_top_k(reranker, candidates):
    with pytest.raises(ValueError):
        reranker.rerank(
            "OPC UA",
            candidates,
            top_k=0
        )