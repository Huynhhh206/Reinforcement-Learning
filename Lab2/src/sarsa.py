"""Shared SARSA API backed by the runnable agent implementation."""

from src.agents.sarsa import train_sarsa as _train_sarsa


def train_sarsa(
    episodes=5000,
    alpha=0.1,
    gamma=0.99,
    epsilon_start=1.0,
    epsilon_min=0.01,
    epsilon_decay=0.999,
    is_slippery=False,
    seed=42,
):
    """Train SARSA and return its Q-table and per-episode rewards."""
    return _train_sarsa(
        episodes=episodes,
        alpha=alpha,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        is_slippery=is_slippery,
        seed=seed,
    )
