# Phase 2: n-step Q-learning — Thuật toán

## 1. Mục tiêu
Cài đặt n-step Q-learning trên CartPole (state đã rời rạc hoá), cập nhật đúng theo cửa sổ `n` bước
và xử lý chính xác các bước cuối episode; hỗ trợ so sánh `n = 1, 3, 5`.

## 2. Các bước thực hiện

| Bước | Việc làm | Chi tiết |
|---|---|---|
| 1 | Khởi tạo Q-table, ε, rng | `Q = defaultdict(float)` key `(state, action)`; `epsilon = 1.0` |
| 2 | Reset episode | `obs = env.reset(seed=seed+episode)`; `states = [discretize(obs)]`; `actions = []`, `rewards = []`; `T = inf`, `t = 0` |
| 3 | Chọn hành động theo ε-greedy | `a_t` từ `Q[state, ·]`; lưu `actions.append(a)` |
| 4 | Step môi trường | Nhận `r`, `obs'`, `terminated/truncated`; lưu `rewards.append(r)`, `states.append(discretize(obs'))`; nếu kết thúc đặt `T = t + 1` |
| 5 | Cập nhật vị trí `τ = t − n + 1` | Nếu `τ ≥ 0`: tính `G` từ reward thật `τ .. min(τ+n, T)−1` |
| 6 | Bootstrap nếu còn tương lai | Nếu `τ + n < T`: cộng `γ^n · max_a Q(states[τ+n], a)` |
| 7 | Cập nhật Q | `Q(states[τ], actions[τ]) += α · (G − Q(...))` |
| 8 | Dừng khi xử lý hết episode | Khi `τ == T − 1` thì break; nếu chưa, `t += 1` và lặp bước 3 |
| 9 | Cuối episode | Giảm `ε = max(ε_min, ε · ε_decay)`, ghi tổng reward, lặp episode |
| 10 | So sánh n = 1, 3, 5 | Vẽ learning curve, tính reward trung bình và độ ổn định |

## 3. Công thức n-step return

```
G_t^(n) = Σ_{i=0}^{n-1} γ^i r_{t+i+1} + γ^n · max_a Q(s_{t+n}, a)     nếu t+n < T
G_t^(n) = Σ_{i=0}^{T-t-1} γ^i r_{t+i+1}                               nếu t+n >= T (chạm cuối episode)
Q(s_t, a_t) ← Q(s_t, a_t) + α · [ G_t^(n) − Q(s_t, a_t) ]
```

- `bootstrap_q = max_a Q(s_{t+n}, a)` nếu còn tương lai, ngược lại `0` (terminated).
- Với `n = 1`: `G_t^(1) = r_{t+1} + γ max_a Q(s_{t+1}, a)`.

## 4. Mã giả

```
function train_nstep(n, episodes, alpha, gamma, epsilon_decay, seed):
    env = make CartPole-v1
    Q = defaultdict(0)
    epsilon = 1.0
    rewards_per_episode = []

    for episode in 1..episodes:
        obs = env.reset(seed=seed+episode)
        states = [discretize(obs)]
        actions = []
        rewards = []
        T = infinity
        t = 0
        total_reward = 0

        while True:
            if t < T:
                a = epsilon_greedy(Q, states[t], epsilon, rng)
                actions.append(a)
                obs', r, terminated, truncated = env.step(a)
                rewards.append(r)
                total_reward += r
                states.append(discretize(obs'))
                if terminated or truncated:
                    T = t + 1

            tau = t - n + 1
            if tau >= 0:
                upper = min(tau + n, T)
                G = sum(gamma^(i - tau) * rewards[i] for i in range(tau, upper))
                if tau + n < T:
                    G += gamma^n * max(Q(states[tau+n], a) for a in actions)
                Q(states[tau], actions[tau]) += alpha * (G - Q(states[tau], actions[tau]))

            if tau == T - 1:
                break
            t += 1

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_per_episode.append(total_reward)

    return Q, rewards_per_episode
```

## 5. Sơ đồ luồng

```mermaid
flowchart TD
    A[Reset episode: states, actions, rewards, T=inf] --> B{t < T?}
    B -->|co| C[Chon a ε-greedy, luu actions]
    C --> D[Step: nhan r, s', done]
    D --> E[Luu rewards, states; neu done thi T = t+1]
    B -->|khong| F
    E --> F["tau = t - n + 1"]
    F --> G{tau >= 0?}
    G -->|co| H["G = sum gamma^(i-tau) r_i, bootstrap neu tau+n < T"]
    H --> I["Q[tau] += alpha * (G - Q[tau])"]
    G -->|khong| J
    I --> J{tau == T - 1?}
    J -->|chua| K[t += 1] --> B
    J -->|roi| L[Giam epsilon, ghi reward]
    L --> M{con episode?}
    M -->|con| A
    M -->|het| N[Tra Q, rewards]
```

## 6. Chạy và kết quả

```bash
python -m src.nstep.nstep_qlearning --n-step 1 --episodes 500
python -m src.nstep.nstep_qlearning --n-step 3 --episodes 500
python -m src.nstep.nstep_qlearning --n-step 5 --episodes 500
```

- Lưu learning curve: `results/plots/nstep{n}_curve.png`.
- In reward trung bình 50 episode cuối.
- Hyperparameters mặc định: `episodes=500`, `alpha=0.1`, `gamma=0.99`, `epsilon_start=1.0`,
  `epsilon_min=0.01`, `epsilon_decay=0.995`, `seed=42`.

## 7. Kết quả cần đạt được
- Cả 3 giá trị `n = 1, 3, 5` đều học được chính sách giữ sào ổn định (reward tăng theo episode).
- Nắm được đánh đổi: `n` lớn lan truyền reward nhanh hơn nhưng learning curve thường dao động hơn;
  `n = 1` ổn định hơn nhưng hội tụ chậm hơn trong việc lan reward.
- Kết luận dựa trên biểu đồ và bảng reward trung bình/độ ổn định nhiều seed, không chỉ một lần chạy.
