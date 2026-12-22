"""4.1-4.4 - DQN: Q-network + Experience Replay + Target Network.

Cong thuc cap nhat (target, dung target network neu bat):
    y = r + gamma * max_a' Q_target(s', a')   (0 neu done)
    Loss = (y - Q(s,a))^2

Vi du:
    python -m src.agents.dqn_agent --env cartpole --episodes 500
    python -m src.agents.dqn_agent --env cartpole --episodes 500 --no-replay
    python -m src.agents.dqn_agent --env cartpole --episodes 500 --no-target-network
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.envs.env_factory import make_env
from src.networks.q_network import QNetwork
from src.buffer.replay_buffer import ReplayBuffer
from src.utils.plotting import plot_learning_curve, plot_loss_curve


def epsilon_greedy(q_network, state, epsilon, n_actions, rng, device):
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    with torch.no_grad():
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        return int(torch.argmax(q_network(state_t)).item())


def train_dqn(env_key="cartpole", episodes=500, gamma=0.99, lr=1e-3,
              batch_size=64, buffer_capacity=10000, target_update_every=200,
              epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.995,
              use_replay=True, use_target_network=True, seed=42):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env(env_key)
    state_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    q_network = QNetwork(state_dim, n_actions).to(device)
    optimizer = torch.optim.Adam(q_network.parameters(), lr=lr)

    if use_target_network:
        target_network = QNetwork(state_dim, n_actions).to(device)
        target_network.load_state_dict(q_network.state_dict())
        target_network.eval()
    else:
        target_network = q_network  # dung chinh mang dang train lam target -> khong on dinh

    buffer = ReplayBuffer(capacity=buffer_capacity, seed=seed) if use_replay else None
    rng = np.random.default_rng(seed)

    epsilon = epsilon_start
    rewards_per_episode, losses = [], []
    global_step = 0

    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode)
        total_reward = 0.0
        done = False

        while not done:
            action = epsilon_greedy(q_network, obs, epsilon, n_actions, rng, device)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if use_replay:
                buffer.push(obs, action, reward, next_obs, float(done))
                can_train = len(buffer) >= batch_size
            else:
                # Khong dung buffer: train ngay tren transition vua thu duoc (online, tuong quan cao)
                states = np.array([obs], dtype=np.float32)
                actions = np.array([action], dtype=np.int64)
                rewards = np.array([reward], dtype=np.float32)
                next_states = np.array([next_obs], dtype=np.float32)
                dones = np.array([float(done)], dtype=np.float32)
                can_train = True

            if can_train:
                if use_replay:
                    states, actions, rewards, next_states, dones = buffer.sample(batch_size)

                states_t = torch.as_tensor(states, device=device)
                actions_t = torch.as_tensor(actions, device=device)
                rewards_t = torch.as_tensor(rewards, device=device)
                next_states_t = torch.as_tensor(next_states, device=device)
                dones_t = torch.as_tensor(dones, device=device)

                q_values = q_network(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_q = target_network(next_states_t).max(dim=1).values
                    target = rewards_t + gamma * next_q * (1.0 - dones_t)

                loss = F.mse_loss(q_values, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())

            if use_target_network and global_step % target_update_every == 0:
                target_network.load_state_dict(q_network.state_dict())

            obs = next_obs
            total_reward += reward
            global_step += 1

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_per_episode.append(total_reward)

    env.close()
    return q_network, rewards_per_episode, losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="cartpole", choices=["cartpole", "lunarlander", "bipedalwalker"])
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--target-update-every", type=int, default=200)
    parser.add_argument("--no-replay", action="store_true")
    parser.add_argument("--no-target-network", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _, rewards, losses = train_dqn(
        env_key=args.env, episodes=args.episodes, gamma=args.gamma, lr=args.lr,
        batch_size=args.batch_size, target_update_every=args.target_update_every,
        epsilon_decay=args.epsilon_decay,
        use_replay=not args.no_replay, use_target_network=not args.no_target_network,
        seed=args.seed,
    )

    tag = args.env
    if args.no_replay:
        tag += "_noreplay"
    if args.no_target_network:
        tag += "_notarget"

    Path("results/plots").mkdir(parents=True, exist_ok=True)
    Path("results/data").mkdir(parents=True, exist_ok=True)
    plot_learning_curve(rewards, f"DQN ({tag}) - reward theo episode", f"results/plots/{tag}_reward.png")
    plot_loss_curve(losses, f"DQN ({tag}) - loss theo iteration", f"results/plots/{tag}_loss.png")

    config = {
        "env": args.env, "episodes": args.episodes, "gamma": args.gamma, "lr": args.lr,
        "batch_size": args.batch_size, "epsilon_decay": args.epsilon_decay,
        "target_update_every": args.target_update_every,
        "use_replay": not args.no_replay, "use_target_network": not args.no_target_network,
        "seed": args.seed, "mean_reward_last_50": float(np.mean(rewards[-50:])),
    }
    Path(f"results/data/{tag}_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
