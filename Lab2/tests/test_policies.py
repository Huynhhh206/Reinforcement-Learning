import numpy as np

from src.policies import epsilon_greedy


def test_epsilon_one_explores():
    q_table = np.zeros((1, 4))
    rng = np.random.default_rng(42)

    actions = [
        epsilon_greedy(q_table, 0, 1.0, rng)
        for _ in range(100)
    ]

    assert len(set(actions)) > 1


def test_ties_are_broken_randomly():
    q_table = np.zeros((1, 4))
    rng = np.random.default_rng(42)

    actions = [
        epsilon_greedy(q_table, 0, 0.0, rng)
        for _ in range(100)
    ]

    assert len(set(actions)) > 1