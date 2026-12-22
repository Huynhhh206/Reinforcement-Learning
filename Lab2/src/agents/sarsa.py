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

from src.agents.q_learning import epsilon_greedy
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
        action = epsilon_greedy(q_table, state, epsilon, n_actions, rng)
        total_reward = 0.0
        done = False

        while not done:
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            # On-policy target: chon san a' theo epsilon-greedy TRUOC khi update
            next_action = epsilon_greedy(q_table, next_state, epsilon, n_actions, rng)

            td_target = reward + gamma * q_table[next_state, next_action]
            q_table[state, action] += alpha * (td_target - q_table[state, action])

            state, action = next_state, next_action
            total_reward += reward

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
    np.save("results/data/sarsa_qtable.npy", q_table)
    plot_learning_curve(rewards, "SARSA - FrozenLake", "results/plots/sarsa_curve.png")
    print(f"Ty le thang 100 episode cuoi: {np.mean(rewards[-100:]):.2%}")


if __name__ == "__main__":
    main()
