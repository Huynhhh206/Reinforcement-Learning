import numpy as np
from src.agents.q_learning import train_q_learning


def test_q_table_shape():
    q_table, rewards = train_q_learning(episodes=10)

    assert q_table.shape == (16, 4)

def test_rewards_length():
    q_table, rewards = train_q_learning(episodes=10)

    assert len(rewards) == 10

def test_q_table_valid():
    q_table, rewards = train_q_learning(episodes=100)

    assert np.all(np.isfinite(q_table))
    assert np.all(q_table >= 0)