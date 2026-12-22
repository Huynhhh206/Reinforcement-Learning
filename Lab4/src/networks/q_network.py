"""Kien truc mang neural xap xi Q(s,a;theta) - dung chung cho DQN.

Input: state vector. Output: 1 node Q-value cho moi action.
Giong kien truc o Lab 3 (3.3), tai su dung lai o day.
"""
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, state_dim, n_actions, hidden_dim=128):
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
