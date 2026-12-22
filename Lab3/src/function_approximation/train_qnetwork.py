"""3.3 - Huan luyen Q-network tren CartPole (chua dung replay buffer / target
network - 2 ky thuat nay thuoc Lab 4). Moi buoc cap nhat mang ngay bang
transition vua thu duoc.

Loss: L = (r + gamma * max_a' Q(s',a') - Q(s,a))^2

Vi du:
    python -m src.function_approximation.train_qnetwork --episodes 300
"""
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import gymnasium as gym

from src.function_approximation.q_network import QNetwork
from src.utils.plotting import plot_learning_curve, plot_error_curve


def epsilon_greedy(q_network, state, epsilon, n_actions, rng, device):
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    with torch.no_grad():
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        return int(torch.argmax(q_network(state_t)).item())


def train_qnetwork(episodes=300, gamma=0.99, lr=1e-3,
                    epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.99, seed=42):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = gym.make("CartPole-v1")
    n_actions = env.action_space.n
    state_dim = env.observation_space.shape[0]

    q_network = QNetwork(state_dim, n_actions).to(device)
    optimizer = torch.optim.Adam(q_network.parameters(), lr=lr)
    rng = np.random.default_rng(seed)

    epsilon = epsilon_start
    rewards_per_episode, losses_per_episode = [], []

    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode)
        total_reward, total_loss, steps = 0.0, 0.0, 0
        done = False

        while not done:
            action = epsilon_greedy(q_network, obs, epsilon, n_actions, rng, device)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            state_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            next_state_t = torch.as_tensor(next_obs, dtype=torch.float32, device=device).unsqueeze(0)

            q_value = q_network(state_t)[0, action]
            with torch.no_grad():
                target = reward if done else reward + gamma * torch.max(q_network(next_state_t)).item()
            loss = F.mse_loss(q_value, torch.tensor(target, dtype=torch.float32, device=device))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_reward += reward
            steps += 1
            obs = next_obs

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_per_episode.append(total_reward)
        losses_per_episode.append(total_loss / max(steps, 1))

    env.close()
    return q_network, rewards_per_episode, losses_per_episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _, rewards, losses = train_qnetwork(args.episodes, args.gamma, args.lr, seed=args.seed)
    plot_learning_curve(rewards, "Q-network - CartPole", "results/plots/qnetwork_reward.png")
    plot_error_curve(losses, "Q-network - loss theo episode",
                      "results/plots/qnetwork_loss.png", ylabel="MSE loss trung binh")
    print(f"Reward trung binh 50 episode cuoi: {np.mean(rewards[-50:]):.2f}")


if __name__ == "__main__":
    main()
