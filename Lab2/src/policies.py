"""Action selection shared by both algorithms."""


def epsilon_greedy(q_table, state, epsilon, rng):
    """
    Xac suat epsilon: action ngau nhien; con lai: action co Q lon nhat.
    QUAN TRONG: nhieu action cung Q thi chon ngau nhien giua chung
    (np.argmax luon chon action 0 khi Q toan 0).
    """
    raise NotImplementedError("TODO")


def decay_epsilon(epsilon, epsilon_min, decay):
    """
    max(epsilon_min, epsilon * decay).
    """
    raise NotImplementedError("TODO")
