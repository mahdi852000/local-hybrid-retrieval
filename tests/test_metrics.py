import pytest

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k
)


def test_precision_at_k():
    retrieved = ["A", "B", "D", "E", "F"]
    relevant = {"A", "B", "C"}

    assert precision_at_k(
        retrieved, relevant, 5
    ) == pytest.approx(0.4)


def test_recall_at_k():
    retrieved = ["A", "B", "D", "E", "F"]
    relevant = {"A", "B", "C"}

    assert recall_at_k(
        retrieved, relevant, 5
    ) == pytest.approx(2 / 3)


def test_reciprocal_rank():
    retrieved = ["D", "A", "B"]

    assert reciprocal_rank(
        retrieved, {"A", "B"}
    ) == pytest.approx(0.5)


def test_reciprocal_rank_no_match():
    assert reciprocal_rank(
        ["D", "E"], {"A"}
    ) == 0.0


def test_ndcg_perfect_ranking():
    relevance = {"A": 3, "B": 2, "C": 1}

    assert ndcg_at_k(
        ["A", "B", "C"],
        relevance,
        3
    ) == pytest.approx(1.0)


def test_ndcg_imperfect_ranking():
    relevance = {"A": 3, "B": 2, "C": 1}

    score = ndcg_at_k(
        ["C", "B", "A"],
        relevance,
        3
    )

    assert 0 < score < 1


def test_ndcg_no_match():
    assert ndcg_at_k(
        ["D", "E"], {"A": 3}, 2
    ) == 0.0


def test_empty_results():
    assert precision_at_k([], {"A"}, 5) == 0.0
    assert recall_at_k([], {"A"}, 5) == 0.0
    assert reciprocal_rank([], {"A"}) == 0.0
    assert ndcg_at_k([], {"A": 3}, 5) == 0.0


def test_empty_ground_truth():
    assert precision_at_k(["A"], set(), 5) == 0.0
    assert recall_at_k(["A"], set(), 5) == 0.0
    assert reciprocal_rank(["A"], set()) == 0.0
    assert ndcg_at_k(["A"], {}, 5) == 0.0


def test_duplicate_results():
    assert precision_at_k(
        ["A", "A"], {"A"}, 2
    ) == pytest.approx(0.5)

    assert recall_at_k(
        ["A", "A"], {"A"}, 2
    ) == pytest.approx(1.0)

    assert ndcg_at_k(
        ["A", "A"], {"A": 3}, 2
    ) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "metric",
    [precision_at_k, recall_at_k, ndcg_at_k]
)
def test_invalid_k(metric):
    with pytest.raises(ValueError):
        metric([], {}, 0)