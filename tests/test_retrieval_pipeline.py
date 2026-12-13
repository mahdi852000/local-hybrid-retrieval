import pytest

from src.models.chunk import Chunk
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.embedding_service import EmbeddingService
from src.retrieval.semantic_retriever import SemanticRetriever
from src.retrieval.reciprocal_rank_fusion import ReciprocalRankFusion
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.retrieval_pipeline import RetrievalPipeline
from src.reranking.cross_encoder_reranker import CrossEncoderReranker


@pytest.fixture(scope="module")
def pipeline():
    texts = [
        "OPC UA is an industrial communication standard.",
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
        fusion=ReciprocalRankFusion()
    )

    pipeline = RetrievalPipeline(
        hybrid_retriever=hybrid,
        reranker=CrossEncoderReranker()
    )

    pipeline.build_index(chunks)

    return pipeline


@pytest.mark.parametrize(
    "mode",
    ["bm25", "semantic", "hybrid", "reranked"]
)
def test_pipeline_search_modes(pipeline, mode):
    results = pipeline.search(
        "OPC UA",
        mode=mode,
        top_k=3
    )

    assert 0 < len(results) <= 3
    assert results[0].chunk.id == "chunk-0"

    assert all(
        result.retrieval_method == mode
        for result in results
    )

    assert [r.rank for r in results] == list(
        range(1, len(results) + 1)
    )


def test_pipeline_semantic_query(pipeline):
    results = pipeline.search(
        "Doctor providing medical care",
        mode="hybrid",
        top_k=3
    )

    assert results[0].chunk.id == "chunk-1"


def test_pipeline_traceability(pipeline):
    results = pipeline.search(
        "OPC UA",
        mode="reranked",
        top_k=3
    )

    assert results[0].chunk.document_id == "doc-1"
    assert results[0].chunk.page_number == 1


def test_pipeline_empty_query(pipeline):
    assert pipeline.search("   ") == []


def test_pipeline_invalid_mode(pipeline):
    with pytest.raises(ValueError):
        pipeline.search("OPC UA", mode="unknown")


def test_pipeline_invalid_top_k(pipeline):
    with pytest.raises(ValueError):
        pipeline.search("OPC UA", top_k=0)