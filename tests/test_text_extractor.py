import pymupdf

from src.ingestion.document_loader import DocumentLoader
from src.ingestion.text_extractor import TextExtractor


def test_extract_txt(tmp_path):
    text = "OPC UA enables industrial interoperability."

    (tmp_path / "sample.txt").write_text(
        text,
        encoding="utf-8"
    )

    loader = DocumentLoader()
    extractor = TextExtractor()

    document = loader.load_documents(tmp_path)[0]
    pages = extractor.extract(document)

    assert len(pages) == 1
    assert pages[0].text == text
    assert pages[0].page_number is None
    assert pages[0].document_id == document.id


def test_extract_pdf(tmp_path):
    file_path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "First page")

        page = pdf.new_page()
        page.insert_text((72, 72), "Second page")

        pdf.save(file_path)

    loader = DocumentLoader()
    extractor = TextExtractor()

    document = loader.load_documents(tmp_path)[0]
    pages = extractor.extract(document)

    assert len(pages) == 2

    assert pages[0].page_number == 1
    assert pages[1].page_number == 2

    assert pages[0].text.strip() == "First page"
    assert pages[1].text.strip() == "Second page"

    assert all(
        page.document_id == document.id
        for page in pages
    )