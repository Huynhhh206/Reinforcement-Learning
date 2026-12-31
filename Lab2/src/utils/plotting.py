"""Ham ve bieu do dung chung."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def plot_learning_curve(rewards, title, save_path, window=100):
    rewards = np.asarray(rewards, dtype=float)
    plt.figure(figsize=(8, 4))
    plt.plot(rewards, alpha=0.3, label="Reward moi episode")
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window) / window, mode="valid")
        plt.plot(range(window - 1, len(rewards)), moving_avg, label=f"Trung binh truot ({window})")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
