"""4.3 - Experience Replay: luu (s, a, r, s', done) va sample mini-batch ngau nhien.

Muc dich: cac transition lien tiep trong 1 episode rat tuong quan (correlated)
voi nhau (state sau chi khac 1 chut so voi state truoc) - train truc tiep tung
buoc se lam mang hoc theo thu tu thien lech. Replay buffer pha vo tuong quan
nay bang cach tron ngau nhien cac transition tu nhieu episode/thoi diem khac
nhau truoc khi train.
"""
import random
from collections import deque

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity=10000, seed=42):
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = self.rng.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)
