from dataclasses import dataclass


@dataclass
class EvaluationResult:
    query_id: str
    category: str
    retrieval_method: str
    top_k: int
    precision: float
    recall: float
    reciprocal_rank: float
    ndcg: float
    latency_ms: float
    retrieved_ids: list[str]