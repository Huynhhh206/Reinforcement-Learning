import numpy as np


def win_rate(rewards, last_n=100):
    rewards = np.asarray(rewards[-last_n:])
    return np.mean(rewards > 0)


def stability(rewards, last_n=100):
    rewards = np.asarray(rewards[-last_n:])
    return np.std(rewards)


def summarize(rewards, last_n=100):
    rewards = np.asarray(rewards[-last_n:])

    if len(rewards) == 0:
        raise ValueError("Rewards không được rỗng")

    return {
        "win_rate": np.mean(rewards > 0),
        "mean_reward": np.mean(rewards),
        "stability": np.std(rewards)
    }