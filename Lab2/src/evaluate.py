
import numpy as np
import gymnasium as gym


def evaluate_policy(q_table, episodes=1000, is_slippery=False, seed=123):
    env = gym.make(
        "FrozenLake-v1",
        is_slippery=is_slippery,
        map_name="4x4"
    )

    rng = np.random.default_rng(seed)

    rewards = []
    steps_list = []

    for episode in range(episodes):
        state, info = env.reset(seed=seed + episode)

        done = False
        total_reward = 0
        steps = 0

        while not done:
            # Chọn hành động tốt nhất, không khám phá
            q_values = q_table[state]
            best_actions = np.flatnonzero(q_values == np.max(q_values))
            action = rng.choice(best_actions)

            state, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated
            total_reward += reward
            steps += 1

        rewards.append(total_reward)
        steps_list.append(steps)

    env.close()

    win_rate = np.mean(np.array(rewards) > 0)
    mean_reward = np.mean(rewards)
    mean_steps = np.mean(steps_list)

    return win_rate, mean_reward, mean_steps
