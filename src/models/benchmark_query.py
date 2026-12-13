from dataclasses import dataclass


@dataclass
class BenchmarkQuery:
    id: str
    query: str
    category: str
    relevance: dict[str, int]

    @property
    def relevant_ids(self) -> set[str]:
        return {
            chunk_id
            for chunk_id, score in self.relevance.items()
            if score > 0
        }