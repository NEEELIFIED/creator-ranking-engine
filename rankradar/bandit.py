"""Contextual bandits (one-step reinforcement learning) for picking creators online.

A brand campaign arrives, the policy books one creator from the candidates, sees a noisy
result, and updates. Regret is the value lost against the best creator in hindsight.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class _RidgeStats:
    """Online ridge regression with a Sherman-Morrison update of the inverse matrix."""

    def __init__(self, d: int, lam: float = 1.0):
        self.A_inv = np.eye(d) / lam
        self.b = np.zeros(d)

    @property
    def theta(self) -> np.ndarray:
        return self.A_inv @ self.b

    def update(self, x: np.ndarray, reward: float) -> None:
        Ax = self.A_inv @ x
        self.A_inv -= np.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b += reward * x


class RandomPolicy:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def select(self, X: np.ndarray) -> int:
        return int(self.rng.integers(len(X)))

    def update(self, x: np.ndarray, reward: float) -> None:
        pass


class GreedyPolicy(_RidgeStats):
    """Books the creator with the best predicted result; explores at random with probability epsilon."""

    def __init__(self, d: int, rng: np.random.Generator, epsilon: float = 0.0, lam: float = 1.0):
        super().__init__(d, lam)
        self.rng, self.epsilon = rng, epsilon

    def select(self, X: np.ndarray) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(X)))
        return int(np.argmax(X @ self.theta))


class LinUCB(_RidgeStats):
    """Optimism under uncertainty: predicted result plus a bonus for creators we know little about."""

    def __init__(self, d: int, alpha: float = 1.0, lam: float = 1.0):
        super().__init__(d, lam)
        self.alpha = alpha

    def select(self, X: np.ndarray) -> int:
        width = np.sqrt(np.einsum("ij,jk,ik->i", X, self.A_inv, X))
        return int(np.argmax(X @ self.theta + self.alpha * width))


class LinTS(_RidgeStats):
    """Linear Thompson sampling: act on a random draw of the model's weights."""

    def __init__(self, d: int, rng: np.random.Generator, v: float = 0.25, lam: float = 1.0):
        super().__init__(d, lam)
        self.rng, self.v = rng, v

    def select(self, X: np.ndarray) -> int:
        cov = self.v ** 2 * (self.A_inv + self.A_inv.T) / 2
        try:
            theta = self.rng.multivariate_normal(self.theta, cov, method="cholesky")
        except np.linalg.LinAlgError:
            theta = self.rng.multivariate_normal(self.theta, cov, method="eigh")
        return int(np.argmax(X @ theta))


def _with_bias(X: np.ndarray) -> np.ndarray:
    return np.hstack([X, np.ones((len(X), 1))])


def run_simulation(system, rounds: int = 1500, k: int = 20, seed: int = 3,
                   alpha: float = 0.1, ts_scale: float = 0.05, noise: float = 0.1) -> pd.DataFrame:
    """Simulate ``rounds`` campaigns and return cumulative regret for each policy."""
    from .data import generate_briefs, sample_candidates, true_value
    from .model import embed, predict

    rng = np.random.default_rng(seed)
    creators = system.creators
    briefs = generate_briefs(rounds, seed=seed + 1000)
    brief_embs = system.embedder.transform([b.text() for b in briefs])
    scale = np.quantile(np.concatenate([true_value(b, creators) for b in briefs[:30]]), 0.99)
    d_raw = len(system.scaler.mean) + 1
    d_neural = system.model.head.in_features + 1

    policies = {
        "Random": (RandomPolicy(rng), "raw"),
        "Greedy (no exploration)": (GreedyPolicy(d_raw, rng, epsilon=0.0), "raw"),
        "ε-greedy (ε = 0.1)": (GreedyPolicy(d_raw, rng, epsilon=0.1), "raw"),
        "LinUCB": (LinUCB(d_raw, alpha=alpha), "raw"),
        "Thompson sampling": (LinTS(d_raw, rng, v=ts_scale), "raw"),
        "Neural-LinUCB (MLP features)": (LinUCB(d_neural, alpha=alpha), "neural"),
    }
    offline = "Offline MLP (no online learning)"
    regret = {name: np.zeros(rounds) for name in [*policies, offline]}

    for t, (brief, brief_emb) in enumerate(zip(briefs, brief_embs)):
        idx = sample_candidates(creators, brief, k, rng)
        feats = system.pair_features(brief, idx, brief_emb).to_numpy(dtype=float)
        values = true_value(brief, creators.iloc[idx]) / scale
        best = values.max()
        contexts = {
            "raw": _with_bias(system.scaler.transform(feats)),
            "neural": _with_bias(embed(system.model, system.scaler, feats)),
        }
        for name, (policy, kind) in policies.items():
            X = contexts[kind]
            arm = policy.select(X)
            policy.update(X[arm], values[arm] + rng.normal(0.0, noise))
            regret[name][t] = best - values[arm]
        regret[offline][t] = best - values[int(np.argmax(predict(system.model, system.scaler, feats)))]

    out = pd.DataFrame({name: np.cumsum(r) for name, r in regret.items()})
    out.index = np.arange(1, rounds + 1)
    out.index.name = "campaign"
    return out
