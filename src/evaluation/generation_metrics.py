import re


def extract_citations(answer: str) -> list[int]:

    return [
        int(match)
        for match in re.findall(
            r"\[S(\d+)\]",
            answer
        )
    ]


def citation_validity(
    answer: str,
    source_count: int
) -> float:

    if source_count < 0:
        raise ValueError("source_count must not be negative")

    citations = extract_citations(answer)

    if not citations:
        return 0.0

    valid_citations = [
        citation
        for citation in citations
        if 1 <= citation <= source_count
    ]

    return len(valid_citations) / len(citations)


def citation_relevance(
    answer: str,
    source_ids: list[str],
    relevant_ids: set[str]
) -> float:

    citations = extract_citations(answer)

    if not citations:
        return 0.0

    relevant_citations = 0

    for citation in citations:

        if not 1 <= citation <= len(source_ids):
            continue

        chunk_id = source_ids[citation - 1]

        if chunk_id in relevant_ids:
            relevant_citations += 1

    return relevant_citations / len(citations)