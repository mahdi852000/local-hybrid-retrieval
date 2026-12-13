from src.models.chunk import Chunk
from src.models.search_result import SearchResult
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.semantic_retriever import SemanticRetriever
from src.retrieval.reciprocal_rank_fusion import ReciprocalRankFusion


class HybridRetriever:

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        semantic_retriever: SemanticRetriever,
        fusion: ReciprocalRankFusion,
        candidate_k: int = 20
    ):
        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive")

        self.bm25_retriever = bm25_retriever
        self.semantic_retriever = semantic_retriever
        self.fusion = fusion
        self.candidate_k = candidate_k
        self._index_built = False

    @property
    def is_indexed(self) -> bool:
        return self._index_built

    def build_index(self, chunks: list[Chunk]) -> None:
        self._index_built = False

        self.bm25_retriever.build_index(chunks)
        self.semantic_retriever.build_index(chunks)

        self._index_built = True

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[SearchResult]:

        if not self._index_built:
            raise RuntimeError("Index has not been built")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not query.strip():
            return []

        candidate_k = max(self.candidate_k, top_k)

        bm25_results = self.bm25_retriever.search(
            query,
            top_k=candidate_k
        )

        semantic_results = self.semantic_retriever.search(
            query,
            top_k=candidate_k
        )

        return self.fusion.fuse(
            [bm25_results, semantic_results],
            top_k=top_k
        )