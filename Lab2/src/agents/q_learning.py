"""Q-learning (off-policy TD control) tren FrozenLake-v1.

Cong thuc cap nhat:
    Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]

Goi la off-policy vi target dung max_a' Q(s',a') (hanh dong toi uu GIA DINH),
khong phai hanh dong thuc te agent se chon o buoc tiep theo.

Vi du:
    python -m src.agents.q_learning --episodes 5000 --is-slippery false
"""
import argparse
import numpy as np
import gymnasium as gym
from pathlib import Path

from src.utils.plotting import plot_learning_curve
from src.policies import epsilon_greedy, decay_epsilon
from core.envs.env_factory import make_frozenlake



def train_q_learning(episodes=5000, alpha=0.1, gamma=0.99,
                      epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.999,
                      is_slippery=False, seed=42):
    env = make_frozenlake(
    is_slippery=is_slippery,
    map_name="4x4"
)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))
    rng = np.random.default_rng(seed)

    epsilon = epsilon_start
    rewards_per_episode = []

    for episode in range(episodes):
        state, info = env.reset(seed=seed + episode)
        total_reward = 0.0
        done = False
        while not done:
            action = epsilon_greedy(q_table, state, epsilon, rng)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Off-policy target: dung max Q(s', .), khong phai action thuc te se chon
            if terminated:
                td_target = reward
            else:
                best_next = np.max(q_table[next_state])
                td_target = reward + gamma * best_next
            q_table[state, action] += alpha * (td_target - q_table[state, action])

            state = next_state
            total_reward += reward

        epsilon = decay_epsilon(epsilon, epsilon_min, epsilon_decay)
        rewards_per_episode.append(total_reward)

    env.close()
    return q_table, rewards_per_episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-decay", type=float, default=0.999)
    parser.add_argument("--is-slippery", type=lambda x: x.lower() == "true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    q_table, rewards = train_q_learning(
        episodes=args.episodes, alpha=args.alpha, gamma=args.gamma,
        epsilon_decay=args.epsilon_decay, is_slippery=args.is_slippery, seed=args.seed,
    )
    Path("results/data").mkdir(parents=True, exist_ok=True)
    Path("results/plots").mkdir(parents=True, exist_ok=True)
    np.save("results/data/q_learning_qtable.npy", q_table)
    plot_learning_curve(rewards, "Q-learning - FrozenLake", "results/plots/q_learning_curve.png")
    print(f"Ty le thang 100 episode cuoi: {np.mean(rewards[-100:]):.2%}")


if __name__ == "__main__":
    main()
