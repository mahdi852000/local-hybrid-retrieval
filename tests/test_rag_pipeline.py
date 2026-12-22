from pathlib import Path
from unittest.mock import Mock

import pytest

from src.models.document import Document
from src.models.chunk import Chunk
from src.models.search_result import SearchResult

from src.rag.rag_pipeline import RAGPipeline

from src.generation.context_builder import ContextBuilder
from src.generation.prompt_builder import PromptBuilder
from src.generation.ollama_client import OllamaClient

from src.retrieval.retrieval_pipeline import RetrievalPipeline


@pytest.fixture
def components():

    retrieval = Mock(spec=RetrievalPipeline)
    ollama = Mock(spec=OllamaClient)

    pipeline = RAGPipeline(
        retrieval_pipeline=retrieval,
        context_builder=ContextBuilder(),
        prompt_builder=PromptBuilder(),
        ollama_client=ollama
    )

    return pipeline, retrieval, ollama


def test_rag_answer(components):

    pipeline, retrieval, ollama = components

    document = Document(
        id="doc-1",
        file_name="opcua.txt",
        file_path=Path("data/documents/opcua.txt"),
        file_type="txt"
    )

    chunk = Chunk(
        id="chunk-1",
        document_id="doc-1",
        text="OPC UA enables industrial interoperability.",
        page_number=None,
        chunk_index=0
    )

    search_result = SearchResult(
        chunk=chunk,
        score=0.95,
        rank=1,
        retrieval_method="hybrid"
    )

    retrieval.search.return_value = [search_result]

    ollama.generate.return_value = (
        "OPC UA enables industrial interoperability [S1]."
    )

    result = pipeline.answer(
        query="What is OPC UA?",
        document_map={"doc-1": document},
        mode="hybrid",
        top_k=5
    )

    assert result.query == "What is OPC UA?"
    assert "[S1]" in result.answer
    assert len(result.sources) == 1
    assert chunk.text in result.context

    retrieval.search.assert_called_once_with(
        query="What is OPC UA?",
        mode="hybrid",
        top_k=5
    )

    ollama.generate.assert_called_once()

    prompt = ollama.generate.call_args.args[0]

    assert chunk.text in prompt
    assert "What is OPC UA?" in prompt


def test_rag_no_results(components):

    pipeline, retrieval, ollama = components

    retrieval.search.return_value = []

    result = pipeline.answer(
        query="Unknown topic",
        document_map={}
    )

    assert result.sources == []
    assert result.context == ""
    assert result.answer == "No relevant documents were found."

    ollama.generate.assert_not_called()


def test_rag_empty_query(components):

    pipeline, retrieval, ollama = components

    with pytest.raises(ValueError):

        pipeline.answer(
            query=" ",
            document_map={}
        )

    retrieval.search.assert_not_called()
    ollama.generate.assert_not_called()