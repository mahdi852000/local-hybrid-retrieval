from src.models.chunk import Chunk
from src.retrieval.embedding_service import EmbeddingService
from src.retrieval.semantic_retriever import SemanticRetriever


def test_semantic_search():
    texts = [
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

    embedding_service = EmbeddingService()
    retriever = SemanticRetriever(embedding_service)

    retriever.build_index(chunks)

    results = retriever.search(
        "Doctor providing medical care",
        top_k=2
    )

    assert len(results) == 2
    assert results[0].chunk.id == "chunk-0"
    assert results[0].rank == 1
    assert results[0].retrieval_method == "semantic"
    assert results[0].score >= results[1].score