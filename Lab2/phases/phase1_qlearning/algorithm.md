# Phase 1 — Q-learning: Thuật toán

## 1. Mục tiêu
Cài đặt Q-learning (off-policy TD control) trên `FrozenLake-v1`: học Q-table từ tương tác với
môi trường và trả về Q-table cùng reward từng episode.

## 2. Các bước thực hiện

| Bước | Việc làm | Input / Output | Giải thích |
|---|---|---|---|
| 1 | Khởi tạo Q-table `|S| × |A|` toàn 0, `ε = ε_start = 1.0` | `n_states`, `n_actions` → `Q`, `ε` | Chưa biết gì về môi trường |
| 2 | Mỗi episode: reset môi trường, nhận `s` | `s` | Episode luôn bắt đầu từ START |
| 3 | Chọn action `a` theo ε-greedy từ `Q[s]` | `s, ε` → `a` | Xác suất `ε` ngẫu nhiên; còn lại `argmax` (đồng điểm chọn ngẫu nhiên) |
| 4 | Thực hiện `a`, nhận `r, s', terminated, truncated` | `a` → `r, s', done` | `done = terminated or truncated` |
| 5 | Cập nhật Q-table | `s, a, r, s', done` → `Q[s,a]` mới | `target = r` nếu terminated, ngược lại `r + γ · max_a' Q[s']` |
| 6 | Chuyển trạng thái `s ← s'`, lặp bước 3 nếu chưa `done` | `s'` | Tiếp tục đến hết episode |
| 7 | Sau episode: giảm `ε` | `ε` → `max(ε_min, ε · decay)` | Chuyển dần từ khám phá sang khai thác |
| 8 | Lặp lại bước 2 cho đến hết số episode | `rewards_per_episode` | Mỗi episode ghi tổng reward |

## 3. Công thức cập nhật

```
target = r                               nếu terminated
       = r + γ · max_a' Q(s', a')        nếu chưa kết thúc
Q(s,a) ← Q(s,a) + α · (target − Q(s,a))
```

Trong code hiện tại (`src/agents/q_learning.py`), `done = terminated or truncated` và target
không bootstrap khi `done`; với FrozenLake, khi `done` thì `r + γ · max Q[s']` cũng bằng `r`
vì `Q` của trạng thái kết thúc bằng 0. Bản lý thuyết đúng nên phân biệt `terminated` (không
bootstrap) và `truncated` (vẫn bootstrap).

## 4. Mã giả

```
function train_q_learning(episodes, alpha, gamma, epsilon_start, epsilon_min,
                          epsilon_decay, is_slippery, seed):
    env = make FrozenLake(is_slippery)
    Q = zeros(n_states, n_actions)
    rng = seeded_rng(seed)
    epsilon = epsilon_start
    rewards = []

    for episode in 1..episodes:
        s = env.reset(seed=seed+episode)
        total_reward = 0
        done = False

        while not done:
            r = rng.random()
            if r < epsilon:
                a = rng.integers(n_actions)              # explore
            else:
                a = argmax of Q[s] (ties random)          # exploit

            s_next, reward, terminated, truncated = env.step(a)
            done = terminated or truncated

            if terminated:
                target = reward
            else:
                target = reward + gamma * max(Q[s_next])

            Q[s, a] += alpha * (target - Q[s, a])
            s = s_next
            total_reward += reward

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards.append(total_reward)

    return Q, rewards
```

## 5. Sơ đồ luồng

```mermaid
flowchart TD
    A[Khởi tạo Q-table = 0, ε = 1.0] --> B[Reset môi trường, nhận state s]
    B --> C{Chọn action theo ε-greedy}
    C -->|explore ε| D[Action ngẫu nhiên]
    C -->|exploit 1-ε| E[Action = argmax Q s,·]
    D --> F[Step: nhận r, s', done]
    E --> F
    F --> G[Cập nhật Q: target = r + γ max Q s',·]
    G --> H{done?}
    H -->|chưa| I[s ← s'] --> C
    H -->|rồi| J[Giảm ε: max ε_min, ε·decay] --> K{còn episode?}
    K -->|còn| B
    K -->|hết| L[Kết thúc — trả Q-table và rewards]
```

## 6. Chạy và kết quả

```bash
python -m src.agents.q_learning --episodes 5000 --is-slippery false --epsilon-decay 0.999
python -m src.agents.q_learning --episodes 5000 --is-slippery true  --epsilon-decay 0.999
```

- Lưu Q-table: `results/data/q_learning_qtable.npy`.
- Vẽ learning curve: `results/plots/q_learning_curve.png` (reward thô + trung bình trượt 100).
- In tỉ lệ thắng trung bình 100 episode cuối.

Hyperparameters mặc định: `alpha=0.1`, `gamma=0.99`, `epsilon_start=1.0`, `epsilon_min=0.01`,
`epsilon_decay=0.999`, `episodes=5000`, `seed=42`.

## 7. Kết quả cần đạt được
- Agent học được đường đi tới đích, tỉ lệ thắng tăng dần theo số episode.
- Ở chế độ không trơn (`is_slippery=False`) Q-table hội tụ về đường đi tối ưu.
- Learning curve tăng rõ rệt và ổn định hơn khi `ε` giảm dần về `ε_min`.
