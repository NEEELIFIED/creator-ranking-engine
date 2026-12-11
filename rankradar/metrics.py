"""Ranking metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def graded_relevance(values: np.ndarray) -> np.ndarray:
    """Turn campaign outcomes into 0-4 relevance grades within one candidate list."""
    values = np.asarray(values, dtype=float)
    q = (np.argsort(np.argsort(values)) + 1) / len(values)
    return np.select([q > 0.95, q > 0.85, q > 0.70, q > 0.50], [4, 3, 2, 1], default=0).astype(float)


def dcg_at_k(rel: np.ndarray, k: int) -> float:
    rel = np.asarray(rel, dtype=float)[:k]
    return float(np.sum((2.0 ** rel - 1.0) / np.log2(np.arange(2, rel.size + 2))))


def ndcg_at_k(rel: np.ndarray, scores: np.ndarray, k: int = 10) -> float:
    rel = np.asarray(rel, dtype=float)
    ideal = dcg_at_k(np.sort(rel)[::-1], k)
    if ideal == 0:
        return 0.0
    return dcg_at_k(rel[np.argsort(-np.asarray(scores))], k) / ideal


def precision_at_k(values: np.ndarray, scores: np.ndarray, k: int = 10) -> float:
    """Share of the picked top k that are in the true top k."""
    picked = set(np.argsort(-np.asarray(scores))[:k])
    best = set(np.argsort(-np.asarray(values))[:k])
    return len(picked & best) / k


def value_captured_at_k(values: np.ndarray, scores: np.ndarray, k: int = 10) -> float:
    """Campaign value of the picked top k, as a share of the best possible top k."""
    values = np.asarray(values, dtype=float)
    picked = values[np.argsort(-np.asarray(scores))[:k]].sum()
    best = np.sort(values)[::-1][:k].sum()
    return float(picked / best) if best > 0 else 0.0


def evaluate_rankings(values: np.ndarray, methods: dict[str, np.ndarray], k: int = 10) -> pd.DataFrame:
    """Compare ranking methods over many candidate lists (one row of ``values`` per campaign)."""
    rels = [graded_relevance(v) for v in values]
    rows = []
    for name, scores in methods.items():
        rows.append({
            "method": name,
            f"NDCG@{k}": np.mean([ndcg_at_k(r, s, k) for r, s in zip(rels, scores)]),
            f"Precision@{k}": np.mean([precision_at_k(v, s, k) for v, s in zip(values, scores)]),
            f"Value captured@{k}": np.mean([value_captured_at_k(v, s, k) for v, s in zip(values, scores)]),
        })
    return pd.DataFrame(rows).set_index("method").round(3)
