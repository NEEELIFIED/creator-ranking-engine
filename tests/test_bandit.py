import numpy as np

from rankradar.bandit import LinTS, LinUCB, RandomPolicy


def _total_regret(policy, theta, rng, rounds=400, k=10):
    regret = 0.0
    for _ in range(rounds):
        X = np.hstack([rng.normal(size=(k, len(theta) - 1)), np.ones((k, 1))])
        values = X @ theta
        arm = policy.select(X)
        policy.update(X[arm], values[arm] + rng.normal(0, 0.1))
        regret += values.max() - values[arm]
    return regret


def test_linucb_and_thompson_beat_random():
    theta = np.array([1.0, -0.5, 0.3, 0.0, 0.2])
    random = _total_regret(RandomPolicy(np.random.default_rng(0)), theta, np.random.default_rng(1))
    ucb = _total_regret(LinUCB(5, alpha=0.5), theta, np.random.default_rng(1))
    ts = _total_regret(LinTS(5, np.random.default_rng(0), v=0.2), theta, np.random.default_rng(1))
    assert ucb < 0.3 * random
    assert ts < 0.3 * random
