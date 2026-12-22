from dataclasses import dataclass
from src.models.faithfulness_result import FaithfulnessResult

@dataclass
class GenerationEvaluationResult:

    query_id: str
    query: str
    category: str
    retrieval_method: str
    top_k: int

    answer: str
    context: str

    citation_count: int
    citation_validity: float
    citation_relevance: float

    rag_latency_ms: float

    retrieved_ids: list[str]
    faithfulness: FaithfulnessResult | None = None
    judge_latency_ms: float | None = None