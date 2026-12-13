from rank_bm25 import BM25Okapi

from src.models.chunk import Chunk
from src.models.search_result import SearchResult
from src.preprocessing.tokenizer import Tokenizer


class BM25Retriever:

    def __init__(self):
        self.tokenizer = Tokenizer()
        self.chunks: list[Chunk] = []
        self.index: BM25Okapi | None = None

    def build_index(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot index empty chunks")

        tokenized_corpus = [
            self.tokenizer.tokenize(chunk.text)
            for chunk in chunks
        ]

        if not any(tokenized_corpus):
            raise ValueError("Corpus contains no tokens")

        self.index = BM25Okapi(tokenized_corpus)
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

        query_tokens = self.tokenizer.tokenize(query)

        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)

        query_terms = set(query_tokens)

        matching_indices = [
            i for i, chunk in enumerate(self.chunks)
            if query_terms.intersection(
                self.tokenizer.tokenize(chunk.text)
            )
        ]

        ranked_indices = sorted(
            matching_indices,
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]

        return [
            SearchResult(
                chunk=self.chunks[index],
                score=float(scores[index]),
                rank=rank,
                retrieval_method="bm25"
            )
            for rank, index in enumerate(
                ranked_indices, start=1
            )
        ]