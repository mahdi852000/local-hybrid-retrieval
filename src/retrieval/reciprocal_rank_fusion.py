from collections import defaultdict

from src.models.chunk import Chunk
from src.models.search_result import SearchResult


class ReciprocalRankFusion:

    def __init__(self, k: int = 60):
        if k <= 0:
            raise ValueError("k must be positive")

        self.k = k

    def fuse(
        self,
        result_lists: list[list[SearchResult]],
        top_k: int = 5
    ) -> list[SearchResult]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        scores: dict[str, float] = defaultdict(float)
        chunks: dict[str, Chunk] = {}

        for results in result_lists:
            seen: set[str] = set()

            for result in results:
                chunk_id = result.chunk.id

                if chunk_id in seen:
                    continue

                seen.add(chunk_id)

                scores[chunk_id] += (
                    1.0 / (self.k + result.rank)
                )

                chunks[chunk_id] = result.chunk

        ranked_ids = sorted(
            scores,
            key=lambda chunk_id: (
                -scores[chunk_id],
                chunk_id
            )
        )[:top_k]

        return [
            SearchResult(
                chunk=chunks[chunk_id],
                score=scores[chunk_id],
                rank=rank,
                retrieval_method="hybrid"
            )
            for rank, chunk_id in enumerate(
                ranked_ids,
                start=1
            )
        ]