from typing import Literal

from src.models.chunk import Chunk
from src.models.search_result import SearchResult
from src.retrieval.hybrid_retriever import HybridRetriever
from src.reranking.cross_encoder_reranker import CrossEncoderReranker


RetrievalMode = Literal[
    "bm25",
    "semantic",
    "hybrid",
    "reranked"
]


class RetrievalPipeline:

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        rerank_candidate_k: int = 20
    ):
        if rerank_candidate_k <= 0:
            raise ValueError(
                "rerank_candidate_k must be positive"
            )

        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.rerank_candidate_k = rerank_candidate_k

    def build_index(self, chunks: list[Chunk]) -> None:
        self.hybrid_retriever.build_index(chunks)

    def search(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5
    ) -> list[SearchResult]:

        if mode not in {
            "bm25", "semantic", "hybrid", "reranked"
        }:
            raise ValueError(f"Unsupported mode: {mode}")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not self.hybrid_retriever.is_indexed:
            raise RuntimeError("Index has not been built")

        if not query.strip():
            return []

        if mode == "bm25":
            return self.hybrid_retriever.bm25_retriever.search(
                query,
                top_k=top_k
            )

        if mode == "semantic":
            return self.hybrid_retriever.semantic_retriever.search(
                query,
                top_k=top_k
            )

        if mode == "hybrid":
            return self.hybrid_retriever.search(
                query,
                top_k=top_k
            )

        candidates = self.hybrid_retriever.search(
            query,
            top_k=max(self.rerank_candidate_k, top_k)
        )

        return self.reranker.rerank(
            query,
            candidates,
            top_k=top_k
        )