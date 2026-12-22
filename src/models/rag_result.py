from dataclasses import dataclass

from src.models.search_result import SearchResult


@dataclass
class RAGResult:

    query: str
    answer: str
    context: str
    sources: list[SearchResult]