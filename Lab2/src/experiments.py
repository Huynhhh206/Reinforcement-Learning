from pathlib import Path

import numpy as np

from config.settings import ALPHA, EPISODES, EPSILON_DECAY, EPSILON_MIN, EPSILON_START, GAMMA, SEEDS
from src.agents.q_learning import train_q_learning
from src.agents.sarsa import train_sarsa
from src.utils.plotting import plot_comparison


def run_comparison(
    is_slippery=True,
    seeds=SEEDS,
    episodes=EPISODES,
    alpha=ALPHA,
    gamma=GAMMA,
    epsilon_start=EPSILON_START,
    epsilon_min=EPSILON_MIN,
    epsilon_decay=EPSILON_DECAY,
    save_path=None,
):
    if not seeds:
        raise ValueError("seeds must contain at least one seed")

    rewards_by_algorithm = {"Q-learning": [], "SARSA": []}
    for seed in seeds:
        _, q_learning_rewards = train_q_learning(
            episodes=episodes,
            alpha=alpha,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
            is_slippery=is_slippery,
            seed=seed,
        )
        _, sarsa_rewards = train_sarsa(
            episodes=episodes,
            alpha=alpha,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
            is_slippery=is_slippery,
            seed=seed,
        )
        rewards_by_algorithm["Q-learning"].append(q_learning_rewards)
        rewards_by_algorithm["SARSA"].append(sarsa_rewards)

    mean_curves = {
        algorithm: np.mean(seed_rewards, axis=0).tolist()
        for algorithm, seed_rewards in rewards_by_algorithm.items()
    }

    if save_path is None:
        save_path = (
            Path("results/phase3_comparison")
            / f"comparison_slippery_{is_slippery}_decay_{epsilon_decay}.png"
        )
    plot_comparison(
        mean_curves,
        title=f"Q-learning vs SARSA (is_slippery={is_slippery}, epsilon_decay={epsilon_decay})",
        save_path=save_path,
    )
    return mean_curves


def run_epsilon_decay_sweep(
    decay_values=(0.99, 0.999, 0.9999),
    episodes=EPISODES,
    is_slippery=False,
    seed=42,
):
    curves_by_decay = {}
    for decay in decay_values:
        print(f"Running epsilon_decay = {decay}")
        save_path = (
            Path("results/phase3_comparison")
            / f"comparison_slippery_{is_slippery}_decay_{decay}.png"
        )
        curves_by_decay[decay] = run_comparison(
            is_slippery=is_slippery,
            seeds=(seed,),
            episodes=episodes,
            epsilon_decay=decay,
            save_path=save_path,
        )

    return curves_by_decay


def run_sarsa_epsilon_decay_sweep(
    decay_values=(0.99, 0.999, 0.9999),
    episodes=EPISODES,
    is_slippery=True,
    seed=42,
    alpha=ALPHA,
    gamma=GAMMA,
    epsilon_start=EPSILON_START,
    epsilon_min=EPSILON_MIN,
    save_path=None,
):
    if len(decay_values) == 0:
        raise ValueError("decay_values must contain at least one value")

    curves_by_decay = {}
    for decay in decay_values:
        print(f"Running SARSA with epsilon_decay = {decay}")
        _, rewards = train_sarsa(
            episodes=episodes,
            alpha=alpha,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_min=epsilon_min,
            epsilon_decay=decay,
            is_slippery=is_slippery,
            seed=seed,
        )
        curves_by_decay[decay] = rewards

    if save_path is None:
        save_path = (
            Path("results/phase3_comparison")
            / f"sarsa_epsilon_decay_slippery_{is_slippery}.png"
        )
    plot_comparison(
        {f"SARSA decay={decay}": rewards for decay, rewards in curves_by_decay.items()},
        title=f"SARSA epsilon decay sweep (is_slippery={is_slippery})",
        save_path=save_path,
    )
    return curves_by_decay