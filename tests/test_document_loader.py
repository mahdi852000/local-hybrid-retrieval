from src.ingestion.document_loader import DocumentLoader


def test_load_supported_documents(tmp_path):
    (tmp_path / "sample.txt").write_text(
        "Sample text",
        encoding="utf-8"
    )

    (tmp_path / "sample.pdf").touch()

    (tmp_path / "image.png").touch()

    loader = DocumentLoader()
    documents = loader.load_documents(tmp_path)

    assert len(documents) == 2

    assert {doc.file_type for doc in documents} == {
        "txt", "pdf"
    }

    assert {doc.file_name for doc in documents} == {
        "sample.txt", "sample.pdf"
    }


def test_document_id_is_stable(tmp_path):
    (tmp_path / "sample.txt").touch()

    loader = DocumentLoader()

    first = loader.load_documents(tmp_path)
    second = loader.load_documents(tmp_path)

    assert first[0].id == second[0].id