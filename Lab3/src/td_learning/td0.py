"""3.1 - TD(0) Prediction vs Monte Carlo Prediction tren CartPole.

Ca hai deu uoc luong V(s) duoi 1 policy random co dinh (prediction task,
khong phai control), tren state da roi rac hoa. Vi khong co V(s) "dung" lam
chuan (CartPole khong giai duoc bang DP chinh xac tren state lien tuc),
sai so bao cao la |V_TD(s) - V_MC(s)| tren cac state da ghe tham moi
episode - dung de xem 2 cach uoc luong co hoi tu ve gan nhau khong,
khong phai sai so so voi gia tri "that".

Vi du:
    python -m src.td_learning.td0 --episodes 500
"""
import argparse
from collections import defaultdict

import numpy as np
import gymnasium as gym

from src.utils.discretization import discretize
from src.utils.plotting import plot_error_curve


def td0_vs_montecarlo(episodes=500, alpha=0.1, gamma=0.99, seed=42):
    env = gym.make("CartPole-v1")
    V_td = defaultdict(float)
    V_mc = defaultdict(float)
    errors_per_episode = []

    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode)
        state = discretize(obs)
        trajectory = []
        done = False

        while not done:
            action = env.action_space.sample()
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_state = discretize(next_obs)
            done = terminated or truncated

            # --- TD(0): cap nhat NGAY, bootstrap bang uoc luong V hien tai ---
            # (day la "khong can doi den cuoi episode" ma de bai hoi)
            target = reward if done else reward + gamma * V_td[next_state]
            V_td[state] += alpha * (target - V_td[state])

            trajectory.append((state, reward))
            state = next_state

        # --- Monte Carlo: phai di het episode moi tinh duoc return G ---
        G = 0.0
        visited = set()
        for s, r in reversed(trajectory):
            G = r + gamma * G
            if s not in visited:  # first-visit MC
                V_mc[s] += alpha * (G - V_mc[s])
                visited.add(s)

        diffs = [abs(V_td[s] - V_mc[s]) for s, _ in trajectory]
        errors_per_episode.append(float(np.mean(diffs)))

    env.close()
    return V_td, V_mc, errors_per_episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    V_td, V_mc, errors = td0_vs_montecarlo(args.episodes, args.alpha, args.gamma, args.seed)
    plot_error_curve(errors, "TD(0) vs Monte Carlo - sai so theo episode",
                      "results/plots/td0_vs_mc_error.png")
    print(f"So state da hoc (TD): {len(V_td)}  |  (MC): {len(V_mc)}")
    print(f"Sai so trung binh 50 episode cuoi: {np.mean(errors[-50:]):.4f}")


if __name__ == "__main__":
    main()
