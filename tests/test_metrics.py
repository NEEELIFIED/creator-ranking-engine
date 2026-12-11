import numpy as np

from rankradar.metrics import graded_relevance, ndcg_at_k, precision_at_k, value_captured_at_k


def test_ndcg_perfect_and_reversed():
    values = np.linspace(0, 1, 60)
    rel = graded_relevance(values)
    assert ndcg_at_k(rel, values, 10) == 1.0
    assert ndcg_at_k(rel, -values, 10) < 0.2


def test_precision_and_value_captured():
    values = np.arange(20.0)
    assert precision_at_k(values, values, 5) == 1.0
    assert precision_at_k(values, -values, 5) == 0.0
    assert value_captured_at_k(values, values, 5) == 1.0
    assert value_captured_at_k(values, -values, 5) < 0.2


def test_graded_relevance_range():
    rel = graded_relevance(np.random.default_rng(0).random(100))
    assert rel.min() == 0 and rel.max() == 4
