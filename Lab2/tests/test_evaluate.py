import numpy as np

from src.evaluate import evaluate_policy


def test_evaluation_does_not_change_q_table():
    q_table = np.random.default_rng(42).random((16, 4))
    original_q_table = q_table.copy()

    evaluate_policy(
        q_table,
        episodes=10,
        is_slippery=False,
        seed=123
    )

    assert np.array_equal(q_table, original_q_table)