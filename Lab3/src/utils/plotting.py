"""Ham ve bieu do dung chung cho ca 3 phan cua lab."""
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


def plot_error_curve(errors, title, save_path, ylabel="Sai so |V_TD - V_MC|"):
    plt.figure(figsize=(8, 4))
    plt.plot(errors)
    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
