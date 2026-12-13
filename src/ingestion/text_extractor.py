import pymupdf

from src.models.document import Document
from src.models.page import Page


class TextExtractor:

    def extract(self, document: Document) -> list[Page]:

        if document.file_type == "pdf":
            return self._extract_pdf(document)

        if document.file_type == "txt":
            return self._extract_txt(document)

        raise ValueError(
            f"Unsupported file type: {document.file_type}"
        )

    def _extract_pdf(self, document: Document) -> list[Page]:

        pages = []

        with pymupdf.open(document.file_path) as pdf:

            for index, page in enumerate(pdf):

                pages.append(Page(
                    document_id=document.id,
                    page_number=index + 1,
                    text=page.get_text()
                ))

        return pages

    def _extract_txt(self, document: Document) -> list[Page]:

        return [
            Page(
                document_id=document.id,
                page_number=None,
                text=document.file_path.read_text(encoding="utf-8")
            )
        ]