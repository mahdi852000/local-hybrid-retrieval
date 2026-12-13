import faiss

from src.models.chunk import Chunk
from src.models.search_result import SearchResult
from src.retrieval.embedding_service import EmbeddingService


class SemanticRetriever:

    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service
        self.chunks: list[Chunk] = []
        self.index: faiss.IndexFlatIP | None = None

    def build_index(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot index empty chunks")

        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_service.encode(texts)

        dimension = self.embedding_service.get_dimension()

        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        self.index = index
        self.chunks = list(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[SearchResult]:

        if self.index is None:
            raise RuntimeError("Index has not been built")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not query.strip():
            return []

        query_embedding = self.embedding_service.encode([query])

        top_k = min(top_k, len(self.chunks))

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        return [
            SearchResult(
                chunk=self.chunks[int(index)],
                score=float(score),
                rank=rank,
                retrieval_method="semantic"
            )
            for rank, (score, index) in enumerate(
                zip(scores[0], indices[0]),
                start=1
            )
        ]