import pytest

from src.models.chunk import Chunk
from src.models.search_result import SearchResult
from src.retrieval.reciprocal_rank_fusion import ReciprocalRankFusion


def create_result(
    chunk_id: str,
    rank: int,
    method: str
) -> SearchResult:

    return SearchResult(
        chunk=Chunk(
            id=chunk_id,
            document_id="doc-1",
            text=f"Content of {chunk_id}",
            page_number=1,
            chunk_index=0
        ),
        score=1.0,
        rank=rank,
        retrieval_method=method
    )


def test_rrf_combines_rankings():
    bm25_results = [
        create_result("A", 1, "bm25"),
        create_result("C", 2, "bm25"),
        create_result("B", 3, "bm25")
    ]

    semantic_results = [
        create_result("B", 1, "semantic"),
        create_result("A", 2, "semantic"),
        create_result("D", 3, "semantic")
    ]

    fusion = ReciprocalRankFusion(k=60)

    results = fusion.fuse(
        [bm25_results, semantic_results],
        top_k=4
    )

    assert [r.chunk.id for r in results] == [
        "A", "B", "C", "D"
    ]

    assert results[0].score == pytest.approx(
        1 / 61 + 1 / 62
    )

    assert [r.rank for r in results] == [1, 2, 3, 4]

    assert all(
        r.retrieval_method == "hybrid"
        for r in results
    )


def test_rrf_respects_top_k():
    fusion = ReciprocalRankFusion()

    results = fusion.fuse(
        [[
            create_result("A", 1, "bm25"),
            create_result("B", 2, "bm25")
        ]],
        top_k=1
    )

    assert len(results) == 1
    assert results[0].chunk.id == "A"


def test_rrf_empty_results():
    fusion = ReciprocalRankFusion()

    assert fusion.fuse([[], []]) == []


def test_rrf_ignores_duplicate_chunks():
    fusion = ReciprocalRankFusion(k=60)

    results = fusion.fuse(
        [[
            create_result("A", 1, "bm25"),
            create_result("A", 2, "bm25")
        ]]
    )

    assert len(results) == 1
    assert results[0].score == pytest.approx(1 / 61)


def test_rrf_invalid_parameters():
    with pytest.raises(ValueError):
        ReciprocalRankFusion(k=0)

    with pytest.raises(ValueError):
        ReciprocalRankFusion().fuse([], top_k=0)