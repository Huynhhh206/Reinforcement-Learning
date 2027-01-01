"""SARSA (on-policy TD control) tren FrozenLake-v1.

Cong thuc cap nhat:
    Q(s,a) <- Q(s,a) + alpha * [r + gamma * Q(s',a') - Q(s,a)]

Goi la on-policy vi target dung Q(s', a') voi a' la hanh dong THUC TE agent
se chon o buoc tiep theo (cung theo epsilon-greedy), khong phai hanh dong
toi uu gia dinh nhu Q-learning. Vi vay SARSA "nhin thay" ca phan kham pha
ngau nhien cua chinh no trong qua trinh hoc, thuong hoc policy an toan hon
o nhung moi truong nhieu trang thai nguy hiem.

Vi du:
    python -m src.agents.sarsa --episodes 5000 --is-slippery false
"""
import argparse
import numpy as np
import gymnasium as gym
from pathlib import Path

from src.evaluate import evaluate_policy
from src.policies import epsilon_greedy
from src.utils.plotting import plot_learning_curve


def train_sarsa(episodes=5000, alpha=0.1, gamma=0.99,
                 epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.999,
                 is_slippery=False, seed=42):
    env = gym.make("FrozenLake-v1", is_slippery=is_slippery)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))
    rng = np.random.default_rng(seed)

    epsilon = epsilon_start
    rewards_per_episode = []

    for episode in range(episodes):
        state, info = env.reset(seed=seed + episode)
        action = epsilon_greedy(q_table, state, epsilon, rng)
        total_reward = 0.0
        done = False

        while not done:
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if terminated:
                td_target = reward
            else:
                # Chon a' truoc khi update va dung lai no o buoc ke tiep.
                next_action = epsilon_greedy(q_table, next_state, epsilon, rng)
                td_target = reward + gamma * q_table[next_state, next_action]

            q_table[state, action] += alpha * (td_target - q_table[state, action])

            total_reward += reward
            if not done:
                state, action = next_state, next_action

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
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

    q_table, rewards = train_sarsa(
        episodes=args.episodes, alpha=args.alpha, gamma=args.gamma,
        epsilon_decay=args.epsilon_decay, is_slippery=args.is_slippery, seed=args.seed,
    )
    Path("results/data").mkdir(parents=True, exist_ok=True)
    Path("results/plots").mkdir(parents=True, exist_ok=True)
    np.save("results/data/sarsa_qtable.npy", q_table)
    plot_learning_curve(rewards, "SARSA - FrozenLake", "results/plots/sarsa_curve.png")
    print(f"Win rate over last 100 episodes: {np.mean(rewards[-100:]):.2%}")
    win_rate, mean_reward, mean_steps = evaluate_policy(
        q_table,
        episodes=1000,
        is_slippery=args.is_slippery,
        seed=args.seed + args.episodes,
    )
    print(
        f"Evaluation over 1000 episodes - "
        f"Win rate: {win_rate:.2%}, Mean reward: {mean_reward:.3f}, "
        f"Mean steps: {mean_steps:.2f}"
    )


if __name__ == "__main__":
    main()
