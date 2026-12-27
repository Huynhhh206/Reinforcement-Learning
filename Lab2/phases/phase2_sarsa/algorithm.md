# Phase 2 — SARSA: Thuật toán

## 1. Mục tiêu
Cài đặt SARSA (on-policy TD control) trên `FrozenLake-v1`, tách biệt rõ điểm chọn `a'` trước khi
cập nhật so với Q-learning, trả về Q-table và reward từng episode.

## 2. Các bước thực hiện

### Bước 1. Khởi tạo môi trường
- Xác định số trạng thái `|S|` và số hành động `|A|` từ `env.observation_space.n`,
  `env.action_space.n`.

### Bước 2. Khởi tạo bảng Q
- Tạo Q-table kích thước `|S| × |A|`, gán tất cả giá trị ban đầu bằng 0.

### Bước 3. Thiết lập siêu tham số
- Learning rate `α`, discount factor `γ`, `ε_start = 1.0`, `ε_min = 0.01`, `ε_decay`,
  số episode huấn luyện, `seed`.

### Bước 4. Khởi tạo mỗi episode
- Reset môi trường để nhận trạng thái ban đầu `s`.
- Chọn hành động `a` theo chính sách ε-greedy **ngay từ đầu episode**.

### Bước 5. Lặp cho đến khi kết thúc episode
- Thực hiện hành động `a`: nhận phần thưởng `r` và trạng thái mới `s'`, cờ `terminated`,
  `truncated`.
- Chọn hành động tiếp theo `a'` từ `s'` theo ε-greedy **trước khi cập nhật** (điểm kỹ thuật dễ
  cài sai nhất).
- Cập nhật Q-value theo công thức SARSA:
  `Q(s,a) ← Q(s,a) + α · [r + γ · Q(s',a') − Q(s,a)]` (nếu `terminated` thì target `= r`).
- Cập nhật trạng thái và hành động: `s ← s'`, `a ← a'` (không chọn lại ở đầu vòng sau).

### Bước 6. Kết thúc episode
- Giảm `ε ← max(ε_min, ε · decay)`, ghi tổng reward của episode, lặp lại cho đến đủ số episode.

### Bước 7. Đánh giá chính sách
- Chọn hành động theo giá trị Q lớn nhất (`argmax`), không cập nhật Q, đo tổng reward và tỉ lệ
  thắng trên nhiều episode.

## 3. Bảng hoạt động

| Bước | Input | Output | Giải thích |
|---|---|---|---|
| Khởi tạo | `\|S\|`, `\|A\|` | Q-table = 0 | Giống Q-learning |
| Reset episode | môi trường | state `s`, action `a` (chọn sẵn) | SARSA chọn `a` ngay từ đầu episode |
| Step | `a` | `r, s', done` | Môi trường phản hồi |
| Chọn action kế | `s'`, Q-table, `ε` | action `a'` | **Chọn trước khi update**, theo cùng policy đang chạy |
| Cập nhật Q | `s,a,r,s',a'` | `Q(s,a)` mới | Dùng `Q(s',a')` thật, không phải `max` |
| Chuyển bước | `s', a'` | `s←s', a←a'` | Mang luôn `a'` đã chọn sang vòng lặp sau, không chọn lại |
| Giảm ε | `ε`, episode | `ε` mới | `ε ← max(ε_min, ε·decay)` |

## 4. Công thức cập nhật

```
target = r                                nếu terminated
       = r + γ · Q(s', a')                nếu chưa kết thúc
Q(s,a) ← Q(s,a) + α · (target − Q(s,a))
```

So với Q-learning: thay `max_a' Q(s',a')` bằng `Q(s',a')` với `a'` là hành động **đã chọn sẵn
theo ε-greedy**, không phải hành động tốt nhất giả định.

## 5. Mã giả

```
function train_sarsa(episodes, alpha, gamma, epsilon_start, epsilon_min,
                     epsilon_decay, is_slippery, seed):
    env = make FrozenLake(is_slippery)
    Q = zeros(n_states, n_actions)
    rng = seeded_rng(seed)
    epsilon = epsilon_start
    rewards = []

    for episode in 1..episodes:
        s = env.reset(seed=seed+episode)
        a = epsilon_greedy(Q, s, epsilon, rng)       # chọn a TRƯỚC vòng lặp
        total_reward = 0
        done = False

        while not done:
            s_next, r, terminated, truncated = env.step(a)
            done = terminated or truncated
            a_next = epsilon_greedy(Q, s_next, epsilon, rng)   # chọn a' TRƯỚC khi update

            if terminated:
                target = r
            else:
                target = r + gamma * Q[s_next, a_next]

            Q[s, a] += alpha * (target - Q[s, a])
            s, a = s_next, a_next
            total_reward += r

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards.append(total_reward)

    return Q, rewards
```

## 6. Sơ đồ luồng

```mermaid
flowchart TD
    A[Khởi tạo Q-table = 0, ε = 1.0] --> B[Reset môi trường, nhận s]
    B --> C0[Chọn action a theo ε-greedy]
    C0 --> F[Step: nhận r, s', done]
    F --> C1[Chọn action a' từ s' theo ε-greedy]
    C1 --> G["Cập nhật Q(s,a) bằng Q(s',a') THẬT (on-policy)"]
    G --> H{done?}
    H -->|chưa| I["s ← s', a ← a'"] --> F
    H -->|rồi| J[Giảm ε] --> K{còn episode?}
    K -->|còn| B
    K -->|hết| L[Kết thúc — trả Q-table và rewards]
```

So với sơ đồ Q-learning (Phase 1): điểm khác là **action `a'` được chọn ngay sau khi step, trước
khi cập nhật và quay lại vòng lặp** — không chọn lại action từ đầu mỗi vòng như Q-learning.

## 7. Chạy và kết quả

```bash
python -m src.agents.sarsa --episodes 5000 --is-slippery false --epsilon-decay 0.999
python -m src.agents.sarsa --episodes 5000 --is-slippery true  --epsilon-decay 0.999
```

- Lưu Q-table: `results/data/sarsa_qtable.npy`.
- Vẽ learning curve: `results/plots/sarsa_curve.png` (reward thô + trung bình trượt 100).
- In tỉ lệ thắng trung bình 100 episode cuối.

Hyperparameters mặc định giống Phase 1: `alpha=0.1`, `gamma=0.99`, `epsilon_start=1.0`,
`epsilon_min=0.01`, `epsilon_decay=0.999`, `episodes=5000`, `seed=42`.

## 8. Kết quả cần đạt được
- Agent học được chính sách tới đích với tỉ lệ thắng tăng theo episode.
- Cùng điều kiện tham số/seed, so sánh trực tiếp với Q-learning để trả lời các câu hỏi ở Phase 3.
