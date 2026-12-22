from pathlib import Path

from src.generation.context_builder import ContextBuilder
from src.models.document import Document
from src.models.chunk import Chunk
from src.models.search_result import SearchResult


def test_build_context():

    document = Document(
        id="doc-1",
        file_name="opcua.pdf",
        file_path=Path("data/documents/opcua.pdf"),
        file_type="pdf"
    )

    chunk = Chunk(
        id="chunk-1",
        document_id="doc-1",
        text="OPC UA enables industrial interoperability.",
        page_number=3,
        chunk_index=0
    )

    result = SearchResult(
        chunk=chunk,
        score=0.95,
        rank=1,
        retrieval_method="hybrid"
    )

    builder = ContextBuilder()

    context = builder.build(
        results=[result],
        document_map={"doc-1": document}
    )

    assert "[S1]" in context
    assert "Source: opcua.pdf" in context
    assert "Page: 3" in context
    assert "Chunk ID: chunk-1" in context
    assert chunk.text in context


def test_empty_results():

    builder = ContextBuilder()

    context = builder.build(
        results=[],
        document_map={}
    )

    assert context == ""


def test_context_without_page_number():

    document = Document(
        id="doc-2",
        file_name="sample.txt",
        file_path=Path("data/documents/sample.txt"),
        file_type="txt"
    )

    chunk = Chunk(
        id="chunk-2",
        document_id="doc-2",
        text="Industrial communication protocol.",
        page_number=None,
        chunk_index=0
    )

    result = SearchResult(
        chunk=chunk,
        score=0.8,
        rank=1,
        retrieval_method="semantic"
    )

    builder = ContextBuilder()

    context = builder.build(
        results=[result],
        document_map={"doc-2": document}
    )

    assert "Source: sample.txt" in context
    assert "Page: N/A" in context