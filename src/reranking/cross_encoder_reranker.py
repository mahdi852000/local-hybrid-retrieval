import numpy as np
from sentence_transformers import CrossEncoder

from src.models.search_result import SearchResult


class CrossEncoderReranker:

    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        device: str = "cpu",
        batch_size: int = 16
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        self.batch_size = batch_size

        self.model = CrossEncoder(
            model_name,
            device=device,
            max_length=512
        )

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 5
    ) -> list[SearchResult]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not query.strip() or not results:
            return []

        pairs = [
            (query, result.chunk.text)
            for result in results
        ]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        scores = np.asarray(scores).reshape(-1)

        if len(scores) != len(results):
            raise RuntimeError("Unexpected number of relevance scores")

        ranked_indices = sorted(
            range(len(results)),
            key=lambda i: (-float(scores[i]), results[i].rank)
        )[:top_k]

        return [
            SearchResult(
                chunk=results[index].chunk,
                score=float(scores[index]),
                rank=rank,
                retrieval_method="reranked"
            )
            for rank, index in enumerate(
                ranked_indices,
                start=1
            )
        ]