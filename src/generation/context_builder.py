from src.models.document import Document
from src.models.search_result import SearchResult


class ContextBuilder:

    def build(
        self,
        results: list[SearchResult],
        document_map: dict[str, Document]
    ) -> str:

        context_parts = []

        for index, result in enumerate(results, start=1):

            chunk = result.chunk
            document = document_map[chunk.document_id]

            page = (
                chunk.page_number
                if chunk.page_number is not None
                else "N/A"
            )

            context_parts.append(
                f"[S{index}]\n"
                f"Source: {document.file_name}\n"
                f"Page: {page}\n"
                f"Chunk ID: {chunk.id}\n"
                f"Content: {chunk.text}"
            )

        return "\n\n".join(context_parts)