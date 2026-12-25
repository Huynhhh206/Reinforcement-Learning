"""Q-learning (off-policy). See phases/phase1_qlearning/algorithm.md"""


def train_q_learning(episodes, alpha, gamma, epsilon_start, epsilon_min, epsilon_decay, is_slippery, seed):
    """
    1. Q = zeros(n_states, n_actions)
    2. Moi episode: reset
    3. Moi buoc: chon a, step, target = r + gamma * max Q[s']
       (terminated thi target = r)
    4. Q[s,a] += alpha * (target - Q[s,a])
    5. Giam epsilon
    Return: q_table, rewards_per_episode
    """
    raise NotImplementedError("TODO")
