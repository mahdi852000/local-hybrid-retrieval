import json

import pytest

from src.evaluation.benchmark_loader import BenchmarkLoader


@pytest.fixture
def loader():
    return BenchmarkLoader()


@pytest.fixture
def corpus_data():
    return [
        {
            "id": "c01",
            "document_id": "doc-1",
            "text": "OPC UA supports industrial communication.",
            "page_number": 1,
            "chunk_index": 0
        },
        {
            "id": "c02",
            "document_id": "doc-1",
            "text": "OPC UA supports secure data exchange.",
            "page_number": 2,
            "chunk_index": 1
        }
    ]


@pytest.fixture
def query_data():
    return [
        {
            "id": "q01",
            "query": "What is OPC UA?",
            "category": "lexical",
            "relevance": {"c01": 3, "c02": 0}
        }
    ]


def write_json(tmp_path, filename, data):
    path = tmp_path / filename

    path.write_text(
        json.dumps(data),
        encoding="utf-8"
    )

    return path


def test_load_corpus(loader, tmp_path, corpus_data):
    path = write_json(
        tmp_path, "corpus.json", corpus_data
    )

    chunks = loader.load_corpus(path)

    assert len(chunks) == 2
    assert chunks[0].id == "c01"
    assert chunks[0].document_id == "doc-1"
    assert chunks[0].page_number == 1


def test_load_queries(
    loader, tmp_path, corpus_data, query_data
):
    chunks = loader.load_corpus(
        write_json(tmp_path, "corpus.json", corpus_data)
    )

    queries = loader.load_queries(
        write_json(tmp_path, "queries.json", query_data),
        chunks
    )

    assert len(queries) == 1
    assert queries[0].id == "q01"
    assert queries[0].relevant_ids == {"c01"}


def test_duplicate_chunk_id(
    loader, tmp_path, corpus_data
):
    corpus_data.append(corpus_data[0].copy())

    path = write_json(
        tmp_path, "corpus.json", corpus_data
    )

    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        loader.load_corpus(path)


def test_empty_corpus(loader, tmp_path):
    path = write_json(tmp_path, "corpus.json", [])

    with pytest.raises(ValueError):
        loader.load_corpus(path)


def test_empty_chunk_text(
    loader, tmp_path, corpus_data
):
    corpus_data[0]["text"] = "   "

    path = write_json(
        tmp_path, "corpus.json", corpus_data
    )

    with pytest.raises(ValueError, match="Empty chunk text"):
        loader.load_corpus(path)


@pytest.mark.parametrize(
    "relevance, error",
    [
        ({"unknown": 3}, "Unknown chunk ID"),
        ({"c01": 4}, "Invalid relevance score"),
        ({"c01": -1}, "Invalid relevance score"),
        ({"c01": 1.5}, "Invalid relevance score"),
        ({"c01": True}, "Invalid relevance score"),
        ({"c01": 0}, "No relevant chunks"),
        ({}, "No relevant chunks")
    ]
)
def test_invalid_relevance(
    loader,
    tmp_path,
    corpus_data,
    query_data,
    relevance,
    error
):
    chunks = loader.load_corpus(
        write_json(tmp_path, "corpus.json", corpus_data)
    )

    query_data[0]["relevance"] = relevance

    path = write_json(
        tmp_path, "queries.json", query_data
    )

    with pytest.raises(ValueError, match=error):
        loader.load_queries(path, chunks)


def test_duplicate_query_id(
    loader, tmp_path, corpus_data, query_data
):
    chunks = loader.load_corpus(
        write_json(tmp_path, "corpus.json", corpus_data)
    )

    query_data.append(query_data[0].copy())

    path = write_json(
        tmp_path, "queries.json", query_data
    )

    with pytest.raises(ValueError, match="Duplicate query ID"):
        loader.load_queries(path, chunks)