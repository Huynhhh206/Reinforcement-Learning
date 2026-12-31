"""Plots required by the lab.


def plot_learning_curve(rewards, title, save_path=None, window=100):
    
    Ve reward tho + trung binh truot.
    
    raise NotImplementedError("TODO")


def plot_comparison(curves: dict, title, save_path=None, window=100):
    
    curves = {ten thuat toan: rewards}. Ve CHUNG 1 bieu do (Bai 2).
    
    raise NotImplementedError("TODO")


def plot_policy(q_table, map_desc, title, save_path=None):
    
    Heatmap max Q tung o + mui ten argmax (nhu hinh trong de).
    Action: 0 trai, 1 xuong, 2 phai, 3 len.
    
    raise NotImplementedError("TODO")"""


import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def plot_learning_curve(rewards, title, save_path=None, window=100):
    rewards = np.asarray(rewards, dtype=float)

    if len(rewards) == 0:
        raise ValueError("Rewards không được rỗng")

    moving_avg = np.convolve(
        rewards,
        np.ones(window) / window,
        mode="valid"
    ) if len(rewards) >= window else None

    plt.figure(figsize=(12, 5))
    plt.plot(rewards, alpha=0.3, label="Reward per episode")

    if moving_avg is not None:
        plt.plot(
            np.arange(window - 1, len(rewards)),
            moving_avg,
            label=f"Moving Average ({window})"
        )

    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title(title)
    plt.legend()
    plt.grid(True)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()

def plot_comparison(curves: dict, title, save_path=None, window=100):
    """
    curves = {ten thuat toan: rewards}
    Ve chung learning curve tren mot bieu do.
    """

    plt.figure(figsize=(12, 5))

    for name, rewards in curves.items():
        rewards = np.asarray(rewards, dtype=float)

        if len(rewards) == 0:
            continue

        if len(rewards) >= window:
            moving_avg = np.convolve(
                rewards,
                np.ones(window) / window,
                mode="valid"
            )

            plt.plot(
                np.arange(window - 1, len(rewards)),
                moving_avg,
                label=name
            )
        else:
            plt.plot(rewards, label=name)

    plt.xlabel("Episode")
    plt.ylabel("Moving Average Reward")
    plt.title(title)
    plt.legend()
    plt.grid(True)

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()

def plot_policy(q_table, map_desc, title, save_path=None):
    rows = len(map_desc)
    cols = len(map_desc[0])

    q_values = np.max(q_table, axis=1).reshape(rows, cols)
    policy = np.argmax(q_table, axis=1).reshape(rows, cols)

    arrows = {
        0: "←",
        1: "↓",
        2: "→",
        3: "↑"
    }

    fig, ax = plt.subplots(figsize=(7, 7))

    image = ax.imshow(q_values, cmap="YlGn")

    for r in range(rows):
        for c in range(cols):
            cell = map_desc[r][c]

            if isinstance(cell, bytes):
                cell = cell.decode()

            if cell == "H":
                text = "H"
            elif cell == "G":
                text = "G"
            elif cell == "S":
                text = "S"
            else:
                state = r * cols + c
                text = arrows[policy[r, c]]

            ax.text(c, r, text, ha="center", va="center", fontsize=16)

    ax.set_title(title)
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="black", linewidth=1)
    fig.colorbar(image, ax=ax, label="Max Q-value")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()