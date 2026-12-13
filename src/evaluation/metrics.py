import math


def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    retrieved = set(retrieved_ids[:k])
    relevant_retrieved = retrieved & relevant_ids

    return len(relevant_retrieved) / k


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant_ids:
        return 0.0

    retrieved = set(retrieved_ids[:k])
    relevant_retrieved = retrieved & relevant_ids

    return len(relevant_retrieved) / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str]
) -> float:

    for rank, chunk_id in enumerate(
        retrieved_ids,
        start=1
    ):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved_ids: list[str],
    relevance_scores: dict[str, int],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    dcg = 0.0
    seen: set[str] = set()

    for rank, chunk_id in enumerate(
        retrieved_ids[:k],
        start=1
    ):
        if chunk_id in seen:
            continue

        seen.add(chunk_id)

        relevance = relevance_scores.get(chunk_id, 0)

        dcg += (
            (2 ** relevance - 1)
            / math.log2(rank + 1)
        )

    ideal_scores = sorted(
        relevance_scores.values(),
        reverse=True
    )[:k]

    idcg = sum(
        (2 ** relevance - 1) / math.log2(rank + 1)
        for rank, relevance in enumerate(
            ideal_scores,
            start=1
        )
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg