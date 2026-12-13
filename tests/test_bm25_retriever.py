from src.models.chunk import Chunk
from src.retrieval.bm25_retriever import BM25Retriever


def test_bm25_search():
    texts = [
        "OPC UA enables industrial interoperability",
        "Python supports machine learning",
        "Java supports object oriented programming",
        "FAISS enables semantic vector search"
    ]

    chunks = [
        Chunk(
            id=f"chunk-{i}",
            document_id=f"doc-{i}",
            text=text,
            page_number=None,
            chunk_index=0
        )
        for i, text in enumerate(texts)
    ]

    retriever = BM25Retriever()
    retriever.build_index(chunks)

    results = retriever.search(
        "OPC UA",
        top_k=2
    )

    assert len(results) == 1
    assert results[0].chunk.id == "chunk-0"
    assert results[0].rank == 1
    assert results[0].retrieval_method == "bm25"
    assert results[0].score > 0