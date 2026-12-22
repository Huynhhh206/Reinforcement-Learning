"""3.3 - Kien truc mang neural xap xi Q(s,a; theta), thay the cho Q-table.

Input: state vector (CartPole: 4 chieu, lien tuc - khong can roi rac hoa nua).
Output: 1 node cho moi action (CartPole: 2 node).
"""
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, state_dim=4, n_actions=2, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, state):
        return self.net(state)


if __name__ == "__main__":
    # Test forward pass (yeu cau 2 cua de bai)
    net = QNetwork()
    dummy_state = torch.zeros((1, 4))
    q_values = net(dummy_state)
    print("Input shape:", dummy_state.shape)
    print("Output Q-values:", q_values)
