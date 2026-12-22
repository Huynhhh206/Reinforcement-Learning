"""3.2 - n-step Q-learning tren CartPole (state da roi rac hoa).

Cong thuc n-step return (bootstrap bang max Q o cuoi cua so n buoc):
    G_t^(n) = r_t + gamma*r_{t+1} + ... + gamma^(n-1)*r_{t+n-1}
              + gamma^n * max_a Q(s_{t+n}, a)

Cai dat theo dung cau truc chi so tau (thoi diem duoc cap nhat) va T
(thoi diem ket thuc episode) nhu trong Sutton & Barto (chuong 7), de
tranh loi o nhung buoc cuoi episode khi chua du n phan thuong.

Vi du:
    python -m src.nstep.nstep_qlearning --n-step 3 --episodes 500
"""
import argparse
from collections import defaultdict

import numpy as np
import gymnasium as gym

from src.utils.discretization import discretize
from src.utils.plotting import plot_learning_curve


def epsilon_greedy(Q, state, epsilon, n_actions, rng):
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    return int(np.argmax([Q[(state, a)] for a in range(n_actions)]))


def train_nstep_qlearning(n_step=3, episodes=500, alpha=0.1, gamma=0.99,
                           epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.995,
                           seed=42):
    env = gym.make("CartPole-v1")
    n_actions = env.action_space.n
    Q = defaultdict(float)
    rng = np.random.default_rng(seed)
    epsilon = epsilon_start
    rewards_per_episode = []

    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode)
        states = [discretize(obs)]
        actions, rewards = [], []
        T = float("inf")
        t = 0
        total_reward = 0.0

        while True:
            if t < T:
                action = epsilon_greedy(Q, states[t], epsilon, n_actions, rng)
                actions.append(action)
                next_obs, reward, terminated, truncated, info = env.step(action)
                rewards.append(reward)
                total_reward += reward
                states.append(discretize(next_obs))
                if terminated or truncated:
                    T = t + 1

            tau = t - n_step + 1  # vi tri se duoc cap nhat o buoc nay
            if tau >= 0:
                upper = min(tau + n_step, T)
                G = sum(gamma ** (i - tau) * rewards[i] for i in range(tau, upper))
                if tau + n_step < T:
                    s_boot = states[tau + n_step]
                    G += gamma ** n_step * max(Q[(s_boot, a)] for a in range(n_actions))
                s_tau, a_tau = states[tau], actions[tau]
                Q[(s_tau, a_tau)] += alpha * (G - Q[(s_tau, a_tau)])

            if tau == T - 1:
                break
            t += 1

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_per_episode.append(total_reward)

    env.close()
    return Q, rewards_per_episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    Q, rewards = train_nstep_qlearning(
        n_step=args.n_step, episodes=args.episodes, alpha=args.alpha,
        gamma=args.gamma, epsilon_decay=args.epsilon_decay, seed=args.seed,
    )
    plot_learning_curve(rewards, f"{args.n_step}-step Q-learning - CartPole",
                        f"results/plots/nstep{args.n_step}_curve.png")
    print(f"Reward trung binh 50 episode cuoi (n={args.n_step}): {np.mean(rewards[-50:]):.2f}")


if __name__ == "__main__":
    main()
