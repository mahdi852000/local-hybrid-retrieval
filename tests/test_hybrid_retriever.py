import pytest

from src.models.chunk import Chunk
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.embedding_service import EmbeddingService
from src.retrieval.semantic_retriever import SemanticRetriever
from src.retrieval.reciprocal_rank_fusion import ReciprocalRankFusion
from src.retrieval.hybrid_retriever import HybridRetriever


@pytest.fixture(scope="module")
def retriever():
    texts = [
        "OPC UA enables communication between industrial systems.",
        "A physician treats patients in a hospital.",
        "Python is a programming language.",
        "Solar panels convert sunlight into electricity.",
        "MongoDB stores data in collections."
    ]

    chunks = [
        Chunk(
            id=f"chunk-{i}",
            document_id="doc-1",
            text=text,
            page_number=1,
            chunk_index=i
        )
        for i, text in enumerate(texts)
    ]

    hybrid = HybridRetriever(
        bm25_retriever=BM25Retriever(),
        semantic_retriever=SemanticRetriever(
            EmbeddingService()
        ),
        fusion=ReciprocalRankFusion(),
        candidate_k=5
    )

    hybrid.build_index(chunks)

    return hybrid


def test_hybrid_lexical_search(retriever):
    results = retriever.search("OPC UA", top_k=3)

    assert len(results) == 3
    assert results[0].chunk.id == "chunk-0"


def test_hybrid_semantic_search(retriever):
    results = retriever.search(
        "Doctor providing medical care",
        top_k=3
    )

    assert results[0].chunk.id == "chunk-1"


def test_hybrid_result_metadata(retriever):
    results = retriever.search("OPC UA", top_k=3)

    assert [r.rank for r in results] == [1, 2, 3]

    assert all(
        r.retrieval_method == "hybrid"
        for r in results
    )

    assert len({r.chunk.id for r in results}) == len(results)

    assert results[0].score >= results[1].score


def test_hybrid_empty_query(retriever):
    assert retriever.search("   ") == []


def test_hybrid_invalid_top_k(retriever):
    with pytest.raises(ValueError):
        retriever.search("OPC UA", top_k=0)


def test_hybrid_top_k_limit(retriever):
    results = retriever.search("OPC UA", top_k=100)

    assert len(results) == 5