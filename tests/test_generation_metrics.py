from src.evaluation.generation_metrics import (
    extract_citations,
    citation_validity,
    citation_relevance
)


def test_extract_citations():

    answer = "First [S1], second [S3], again [S1]."

    assert extract_citations(answer) == [1, 3, 1]


def test_all_valid_citations():

    assert citation_validity(
        "Answer [S1] [S2]",
        source_count=2
    ) == 1.0


def test_invalid_citation():

    assert citation_validity(
        "Answer [S1] [S8]",
        source_count=3
    ) == 0.5


def test_zero_citation_index():

    assert citation_validity(
        "Answer [S0]",
        source_count=3
    ) == 0.0


def test_no_citations():

    assert citation_validity(
        "Answer without references",
        source_count=3
    ) == 0.0


def test_citation_relevance():

    score = citation_relevance(
        answer="Answer [S1] [S2]",
        source_ids=["chunk-1", "chunk-2"],
        relevant_ids={"chunk-1"}
    )

    assert score == 0.5


def test_relevance_with_invalid_citation():

    score = citation_relevance(
        answer="Answer [S1] [S8]",
        source_ids=["chunk-1"],
        relevant_ids={"chunk-1"}
    )

    assert score == 0.5