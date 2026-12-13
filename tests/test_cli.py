import sys
from unittest.mock import Mock

import pytest

from src.main import parse_arguments, main
from src.models.search_result import SearchResult


def test_default_arguments(monkeypatch, tmp_path):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--documents", str(tmp_path),
            "--query", "OPC UA"
        ]
    )

    args = parse_arguments()

    assert args.query == "OPC UA"
    assert args.documents == tmp_path
    assert args.mode == "hybrid"
    assert args.top_k == 5
    assert args.chunk_size == 150
    assert args.overlap == 30


def test_custom_arguments(monkeypatch, tmp_path):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--documents", str(tmp_path),
            "--query", "Industrial communication",
            "--mode", "semantic",
            "--top-k", "3",
            "--chunk-size", "100",
            "--overlap", "20"
        ]
    )

    args = parse_arguments()

    assert args.mode == "semantic"
    assert args.top_k == 3
    assert args.chunk_size == 100
    assert args.overlap == 20


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--top-k", "0"],
        ["--top-k", "-1"],
        ["--chunk-size", "0"],
        ["--overlap", "-1"],
        ["--overlap", "150"],
        ["--mode", "invalid"],
        ["--query", "   "]
    ]
)
def test_invalid_arguments(
    monkeypatch,
    tmp_path,
    extra_args
):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--documents", str(tmp_path),
            "--query", "OPC UA"
        ] + extra_args
    )

    with pytest.raises(SystemExit) as exc:
        parse_arguments()

    assert exc.value.code == 2


def test_missing_document_directory(
    monkeypatch,
    tmp_path
):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--documents", str(tmp_path / "missing"),
            "--query", "OPC UA"
        ]
    )

    with pytest.raises(SystemExit) as exc:
        parse_arguments()

    assert exc.value.code == 2


def test_empty_document_directory(
    monkeypatch,
    tmp_path,
    capsys
):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--documents", str(tmp_path),
            "--query", "OPC UA"
        ]
    )

    main()

    output = capsys.readouterr().out

    assert "No supported documents found." in output


def test_cli_search(monkeypatch, tmp_path, capsys):

    document = tmp_path / "sample.txt"

    document.write_text(
        "OPC UA enables industrial interoperability.",
        encoding="utf-8"
    )

    pipeline = Mock()

    def fake_search(query, mode, top_k):

        chunks = pipeline.build_index.call_args.args[0]

        return [
            SearchResult(
                chunk=chunks[0],
                score=0.95,
                rank=1,
                retrieval_method=mode
            )
        ]

    pipeline.search.side_effect = fake_search

    monkeypatch.setattr(
        "src.main.create_pipeline",
        lambda: pipeline
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--documents", str(tmp_path),
            "--query", "OPC UA",
            "--mode", "hybrid"
        ]
    )

    main()

    output = capsys.readouterr().out

    assert "Documents: 1" in output
    assert "Chunks: 1" in output
    assert "Results found: 1" in output
    assert "Rank: 1" in output
    assert "Source: sample.txt" in output
    assert "Method: hybrid" in output
    assert "Page: N/A" in output
    assert "Chunk ID:" in output
    assert "OPC UA enables industrial interoperability." in output

    pipeline.build_index.assert_called_once()

    pipeline.search.assert_called_once_with(
        query="OPC UA",
        mode="hybrid",
        top_k=5
    )