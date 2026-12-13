from uuid import uuid5, NAMESPACE_URL

from src.models.chunk import Chunk
from src.models.page import Page
from src.preprocessing.text_cleaner import TextCleaner


class TextChunker:

    def __init__(
        self,
        chunk_size: int = 150,
        overlap: int = 30
    ):
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive")

        if not 0 <= overlap < chunk_size:
            raise ValueError("Invalid overlap")

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.cleaner = TextCleaner()

    def chunk(self, pages: list[Page]) -> list[Chunk]:

        chunks = []
        chunk_index = 0

        for page in pages:

            words = self.cleaner.clean(page.text).split()

            step = self.chunk_size - self.overlap

            for start in range(0, len(words), step):

                end = start + self.chunk_size
                chunk_text = " ".join(words[start:end])

                chunks.append(Chunk(
                    id=str(uuid5(
                        NAMESPACE_URL,
                        f"{page.document_id}:{chunk_index}"
                    )),
                    document_id=page.document_id,
                    text=chunk_text,
                    page_number=page.page_number,
                    chunk_index=chunk_index
                ))

                chunk_index += 1

                if end >= len(words):
                    break

        return chunks