import json
from pathlib import Path

from src.models.chunk import Chunk
from src.models.benchmark_query import BenchmarkQuery


class BenchmarkLoader:

    def load_corpus(self, path: Path) -> list[Chunk]:
        with path.open(encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, list) or not data:
            raise ValueError("Corpus must be a non-empty list")

        chunks = [Chunk(**item) for item in data]

        chunk_ids = set()

        for chunk in chunks:
            if not chunk.id.strip():
                raise ValueError("Empty chunk ID")

            if chunk.id in chunk_ids:
                raise ValueError(
                    f"Duplicate chunk ID: {chunk.id}"
                )

            if not chunk.text.strip():
                raise ValueError(
                    f"Empty chunk text: {chunk.id}"
                )

            chunk_ids.add(chunk.id)

        return chunks

    def load_queries(
        self,
        path: Path,
        chunks: list[Chunk]
    ) -> list[BenchmarkQuery]:

        with path.open(encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, list) or not data:
            raise ValueError("Queries must be a non-empty list")

        queries = [
            BenchmarkQuery(**item)
            for item in data
        ]

        chunk_ids = {chunk.id for chunk in chunks}
        query_ids = set()

        for query in queries:
            if not query.id.strip():
                raise ValueError("Empty query ID")

            if query.id in query_ids:
                raise ValueError(
                    f"Duplicate query ID: {query.id}"
                )

            if not query.query.strip():
                raise ValueError(
                    f"Empty query: {query.id}"
                )

            if not query.category.strip():
                raise ValueError(
                    f"Empty category: {query.id}"
                )

            for chunk_id, score in query.relevance.items():

                if chunk_id not in chunk_ids:
                    raise ValueError(
                        f"Unknown chunk ID: {chunk_id} "
                        f"in query {query.id}"
                    )

                if type(score) is not int or not 0 <= score <= 3:
                    raise ValueError(
                        f"Invalid relevance score: {score}"
                    )

            if not query.relevant_ids:
                raise ValueError(
                    f"No relevant chunks for query {query.id}"
                )

            query_ids.add(query.id)

        return queries