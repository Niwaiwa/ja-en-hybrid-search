import math

from hybrid_search.eval.metrics import dcg, mean, ndcg_at_k, percentile, recall_at_k


def test_dcg_binary_positions() -> None:
    assert dcg([1, 0, 1], 3) == 1.0 + 0.5


def test_perfect_ranking_ndcg_is_one() -> None:
    qrels = {"a": 1, "b": 1}
    assert ndcg_at_k(["a", "b", "c"], qrels, 10) == 1.0


def test_ndcg_penalizes_a_relevant_document_below_an_irrelevant_one() -> None:
    qrels = {"a": 1, "c": 1}
    score = ndcg_at_k(["a", "b", "c"], qrels, 3)
    ideal = 1.0 + (1.0 / math.log2(3))
    assert math.isclose(score, 1.5 / ideal)


def test_ndcg_ignores_duplicate_ids_and_empty_qrels() -> None:
    assert ndcg_at_k(["a", "a"], {"a": 1}, 10) == 1.0
    assert ndcg_at_k(["a"], {}, 10) == 0.0


def test_recall_is_fraction_of_relevant_documents_inside_k() -> None:
    qrels = {"a": 1, "b": 1, "c": 0}
    assert recall_at_k(["a", "x", "b"], qrels, 2) == 0.5
    assert recall_at_k(["a", "b"], qrels, 10) == 1.0
    assert recall_at_k(["a"], {}, 10) == 0.0


def test_percentile_interpolates() -> None:
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([8], 0.95) == 8
    assert percentile([], 0.95) == 0
    assert mean([1, 2, 3]) == 2
