"""SARSA (on-policy). See phases/phase2_sarsa/algorithm.md"""


def train_sarsa(episodes, alpha, gamma, epsilon_start, epsilon_min, epsilon_decay, is_slippery, seed):
    """
    1. Q = zeros
    2. Moi episode: reset, chon a TRUOC vong lap
    3. step, chon a' tu s', target = r + gamma * Q[s',a']
       (terminated thi target = r)
    4. Cap nhat, roi s = s', a = a'
    Return: q_table, rewards_per_episode
    """
    raise NotImplementedError("TODO")
