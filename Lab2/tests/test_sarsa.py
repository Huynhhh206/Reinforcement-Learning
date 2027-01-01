import sys
from types import SimpleNamespace

import numpy as np

from src.agents import sarsa
from src.sarsa import train_sarsa as train_sarsa_api


def test_q_table_shape():
    q_table, rewards = sarsa.train_sarsa(episodes=10)

    assert q_table.shape == (16, 4)
    assert len(rewards) == 10


def test_shared_sarsa_api_matches_agent():
    parameters = {
        "episodes": 8,
        "alpha": 0.2,
        "gamma": 0.95,
        "epsilon_start": 0.8,
        "epsilon_min": 0.05,
        "epsilon_decay": 0.99,
        "is_slippery": True,
        "seed": 17,
    }

    shared_q_table, shared_rewards = train_sarsa_api(**parameters)
    agent_q_table, agent_rewards = sarsa.train_sarsa(**parameters)

    assert np.array_equal(shared_q_table, agent_q_table)
    assert shared_rewards == agent_rewards


def test_next_action_is_reused(monkeypatch):
    class FakeEnv:
        observation_space = SimpleNamespace(n=3)
        action_space = SimpleNamespace(n=4)

        def __init__(self):
            self.actions = []

        def reset(self, seed):
            return 0, {}

        def step(self, action):
            self.actions.append(action)
            if len(self.actions) == 1:
                return 1, 0.0, False, False, {}
            return 2, 1.0, True, False, {}

        def close(self):
            pass

    env = FakeEnv()
    selected_states = []
    selected_actions = iter((1, 2))

    def choose_action(q_table, state, epsilon, rng):
        selected_states.append(state)
        return next(selected_actions)

    monkeypatch.setattr(sarsa.gym, "make", lambda *args, **kwargs: env)
    monkeypatch.setattr(sarsa, "epsilon_greedy", choose_action)

    q_table, _ = sarsa.train_sarsa(episodes=1, epsilon_start=0.0)

    assert env.actions == [1, 2]
    assert selected_states == [0, 1]
    assert q_table[1, 2] == 0.1


def test_main_evaluates_trained_policy(monkeypatch, tmp_path, capsys):
    q_table = np.zeros((16, 4))
    evaluation_args = {}

    def evaluate_policy(table, episodes, is_slippery, seed):
        evaluation_args.update(
            table=table,
            episodes=episodes,
            is_slippery=is_slippery,
            seed=seed,
        )
        return 0.5, 0.5, 7.0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["sarsa", "--episodes", "3", "--is-slippery", "true", "--seed", "10"],
    )
    monkeypatch.setattr(sarsa, "train_sarsa", lambda **kwargs: (q_table, [0.0] * 3))
    monkeypatch.setattr(sarsa, "evaluate_policy", evaluate_policy)
    monkeypatch.setattr(sarsa.np, "save", lambda *args, **kwargs: None)
    monkeypatch.setattr(sarsa, "plot_learning_curve", lambda *args, **kwargs: None)

    sarsa.main()

    assert evaluation_args == {
        "table": q_table,
        "episodes": 1000,
        "is_slippery": True,
        "seed": 13,
    }
    assert "Evaluation over 1000 episodes" in capsys.readouterr().out
