# Thuật toán Phase 2: DQN cơ bản

## 1. Mục tiêu

Huấn luyện `QNetwork` bằng vòng lặp tương tác với môi trường theo chính sách ε-greedy,
cập nhật trọng số bằng TD target và MSE loss.

## 2. Các bước thực hiện

| Bước | Việc làm | Chi tiết |
|---|---|---|
| 1 | Khởi tạo môi trường, mạng, optimizer | `make_env(env_key)`, `QNetwork(state_dim, n_actions)`, `Adam(lr)`, `device` CUDA/CPU |
| 2 | Reset môi trường cho episode | `obs, info = env.reset(seed=seed + episode)` |
| 3 | Chọn action ε-greedy | Với xác suất ε random; ngược lại `argmax Q_θ(s, ·)` không grad |
| 4 | Thực hiện bước | `next_obs, reward, terminated, truncated, info = env.step(action)`; `done = terminated or truncated` |
| 5 | (Phase 3) lưu transition | `buffer.push(obs, action, reward, next_obs, float(done))` |
| 6 | (Phase 4) tính target | `y = r + γ · max_a' Q_target(s', a') · (1 − done)` trong `torch.no_grad()` |
| 7 | Tính loss và cập nhật | `q = Q_θ(s, a)` qua `gather`; `loss = mse_loss(q, y)`; `zero_grad → backward → step` |
| 8 | Đồng bộ target network | Mỗi `target_update_every` bước: `target_network.load_state_dict(q_network.state_dict())` |
| 9 | Kết thúc episode | Cộng reward, giảm ε: `ε = max(ε_min, ε · ε_decay)`, lưu reward |
| 10 | Lặp và trả kết quả | Trả `q_network, rewards_per_episode, losses` |

## 3. Mã giả chi tiết

```
Khởi tạo Q_θ, Q_target ← copy(θ), optimizer Adam(lr), epsilon ← 1.0
for episode = 0 .. episodes-1:
    s ← reset(seed = seed + episode)
    total_reward ← 0
    done ← False
    while not done:
        # 1. Thu thập
        a ← epsilon_greedy(Q_θ, s, epsilon)
        s', r, terminated, truncated ← env.step(a)
        done ← terminated or truncated
        total_reward ← total_reward + r

        # 2. Chọn batch
        nếu use_replay:
            buffer.push(s, a, r, s', done)
            nếu len(buffer) < batch_size: s ← s'; continue
            states, actions, rewards, next_states, dones ← buffer.sample(batch_size)
        ngược lại:
            batch = [ (s, a, r, s', done) ]

        # 3. Tính target
        với no_grad:
            next_q ← max_{a'} Q_target(next_states, a')
            y ← rewards + γ · next_q · (1 − dones)

        # 4. Loss & cập nhật
        q ← Q_θ(states)[actions]
        loss ← mean((y − q)²)
        Adam step trên θ

        # 5. Đồng bộ target
        nếu use_target_network và global_step % target_update_every == 0:
            θ⁻ ← θ

        s ← s'; global_step ← global_step + 1
    epsilon ← max(epsilon_min, epsilon · epsilon_decay)
    rewards_per_episode.append(total_reward)
```

## 4. Luồng xử lý

```mermaid
flowchart TD
    A[Reset env] --> B[Chọn action ε-greedy]
    B --> C[env.step → s', r, done]
    C --> D{Replay bật?}
    D -- Có --> E[push transition<br/>chờ đủ batch → sample]
    D -- Không --> F[Dùng transition hiện tại]
    E --> G[Tính Q s,a và target y = r + γ max Q target s']
    F --> G
    G --> H[MSE loss → backprop → Adam]
    H --> I{Đủ N bước?}
    I -- Có --> J[target_net ← q_net]
    I -- Không --> K[Tiếp tục]
    J --> K
    K --> L{Episode kết thúc?}
    L -- Không --> B
    L -- Có --> M[ε ← max ε_min, ε·decay]
    M --> N{Còn episode?}
    N -- Có --> A
    N -- Không --> O[Trả mạng, rewards, losses]
```

## 5. Ánh xạ code

| Bước | Hàm / dòng trong `src/agents/dqn_agent.py` |
|---|---|
| Chọn action | `epsilon_greedy(...)` |
| Reset | `env.reset(seed=seed + episode)` |
| Step | `env.step(action)` |
| Mạng / optimizer | `QNetwork(...)`, `torch.optim.Adam(...)` |
| Target | `target_network(next_states_t).max(dim=1).values` |
| Loss | `F.mse_loss(q_values, target)` |
| Overwrite | `q_network` / `target_network` theo `use_target_network` |
| CLI | `python -m src.agents.dqn_agent --env cartpole --episodes 500` |

## 6. Lưu ý khi cài đặt

- `torch.as_tensor(..., dtype=torch.float32, device=device)` cho `states`, `rewards`, `next_states`, `dones`;
  riêng `actions` dùng `torch.int64` (kiểu chỉ số cho `gather`/`unsqueeze`).
- `torch.no_grad()` bắt buộc quanh phần tính target; nếu quên, gradient sẽ chảy vào target và làm sai mục tiêu.
- `optimizer.zero_grad()` trước `backward()` để không cộng dồn gradient giữa các bước.
- Khi `use_target_network = False`, biến `target_network` trỏ chính `q_network` (không copy) —
  target thay đổi theo từng bước cập nhật.
- Khi `use_replay = False`, mỗi bước chỉ tạo batch kích thước 1, train ngay; không chờ `batch_size`.
- `done` lưu vào buffer dưới dạng `float` (`0.0`/`1.0`) để nhân trực tiếp với tensor.
