import numpy as np


def epsilon_greedy(q_table, state, epsilon, rng):
    if rng.random() < epsilon:
        # Exploration: chọn hành động ngẫu nhiên
        return rng.integers(q_table.shape[1])

    # Exploitation: tìm hành động có Q-value lớn nhất
    q_values = q_table[state]

    # Lấy tất cả action có Q-value lớn nhất
    best_actions = np.flatnonzero(q_values == np.max(q_values))

    # Chọn ngẫu nhiên nếu có nhiều action bằng nhau
    return rng.choice(best_actions)


def decay_epsilon(epsilon, epsilon_min, decay):
    return max(epsilon_min, epsilon * decay)