"""Ham ve bieu do dung chung."""
import numpy as np
import matplotlib.pyplot as plt


def plot_learning_curve(rewards, title, save_path, window=20):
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


def plot_loss_curve(losses, title, save_path):
    plt.figure(figsize=(8, 4))
    plt.plot(losses)
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
