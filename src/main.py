from pathlib import Path

from src.ingestion.document_loader import DocumentLoader
from src.ingestion.text_extractor import TextExtractor
from src.preprocessing.text_chunker import TextChunker


def main():
    loader = DocumentLoader()
    extractor = TextExtractor()
    chunker = TextChunker()

    documents = loader.load_documents(Path("data/documents"))

    for document in documents:
        pages = extractor.extract(document)
        chunks = chunker.chunk(pages)

        for chunk in chunks:
            print(chunk)


if __name__ == "__main__":
    main()