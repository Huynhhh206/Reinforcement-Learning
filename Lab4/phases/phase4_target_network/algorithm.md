# Thuật toán Phase 4: Target Network

## 1. Mục tiêu

Tách mạng dùng để tính TD target (`target_network`, tham số `θ⁻`) khỏi mạng đang được huấn luyện
(`q_network`, tham số `θ`), và đồng bộ trọng số định kỳ mỗi `N` bước để ổn định quá trình học.

## 2. Các bước thực hiện

| Bước | Việc làm | Chi tiết |
|---|---|---|
| 1 | Tạo hai mạng cùng kiến trúc | `q_network = QNetwork(state_dim, n_actions)`; `target_network = QNetwork(...)` |
| 2 | Đồng bộ ban đầu | `target_network.load_state_dict(q_network.state_dict())`; `target_network.eval()` |
| 3 | Chọn action & thu thập | Dùng `q_network` để chọn action ε-greedy (online net) |
| 4 | Tính target bằng target net | Trong `torch.no_grad()`: `next_q = max_a' target_network(s')` |
| 5 | Tạo target | `y = r + γ · next_q · (1 − done)` |
| 6 | Train mạng online | `loss = MSE(q_network(s)[a], y)`; `backward()`; `optimizer.step()` |
| 7 | Đồng bộ định kỳ | Nếu `global_step % target_update_every == 0`: `target_network ← q_network` |
| 8 | Lặp | `global_step += 1` sau mỗi bước môi trường |

## 3. Mã giả

```
# Khởi tạo
Q ← QNetwork(state_dim, n_actions)
Q_target ← QNetwork(state_dim, n_actions)
copy_weights(Q_target ← Q)
đặt Q_target ở chế độ eval (không cập nhật bằng gradient)

global_step ← 0
for mỗi bước môi trường:
    chọn a bằng ε-greedy với Q
    quan sát s', r, done
    (tùy chọn) push vào replay buffer

    với no_grad:
        next_q ← max_{a'} Q_target(s', a')
        y ← r + γ · next_q · (1 − done)

    q ← Q(s, a)
    loss ← mean((q − y)²)
    optimizer.zero_grad(); loss.backward(); optimizer.step()

    nếu global_step % N == 0:          # N = target_update_every = 200
        copy_weights(Q_target ← Q)

    global_step ← global_step + 1
```

## 4. Luồng xử lý

```mermaid
flowchart LR
    A["q_network (θ)"] -->|"chọn action ε-greedy"| B["transition (s, a, r, s', done)"]
    C["target_network (θ⁻)<br/>eval + no_grad"] -->|"tính max Q_target(s',·)"| D["target y"]
    B --> D
    D --> E["loss = (y − Q_θ(s,a))²"]
    E --> F["Cập nhật θ (Adam)"]
    F -->|"mỗi N bước"| G["copy θ → θ⁻"]
    G --> C
    A -.->|"Q(s,a)"| E
```

## 5. Ánh xạ code

```python
# Khởi tạo (trong train_dqn)
if use_target_network:
    target_network = QNetwork(state_dim, n_actions).to(device)
    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()
else:
    target_network = q_network

# Tính target
with torch.no_grad():
    next_q = target_network(next_states_t).max(dim=1).values
    target = rewards_t + gamma * next_q * (1.0 - dones_t)

# Đồng bộ định kỳ (sau optimizer.step)
if use_target_network and global_step % target_update_every == 0:
    target_network.load_state_dict(q_network.state_dict())
```

| Thành phần | Vị trí / tham số |
|---|---|
| Chu kỳ đồng bộ | `target_update_every = 200` (CLI: `--target-update-every`) |
| Bộ đếm bước | `global_step` (tăng mỗi bước môi trường) |
| Chạy trên GPU/CPU | Cả hai mạng `.to(device)`, tensor cùng `device` |
| Cờ tắt | `--no-target-network` → `use_target_network = False` |

## 6. Lưu ý triển khai

- **Không** lan truyền gradient qua target: `torch.no_grad()` bắt buộc. Nếu thiếu, `backward()`
  có thể cần bộ nhớ lớn hơn và cập nhật sai `target_network`/đồ thị.
- `load_state_dict` thay toàn bộ tham số (hard update). Không dùng cùng object Python cho hai mạng
  khi bật target network (tránh `target_network is q_network` làm mất tác dụng).
- Chu kỳ tính theo **bước môi trường** (`global_step`), không phải episode hay lần cập nhật gradient.
- Lần đồng bộ tại `global_step = 0` là vô hại (hai mạng vốn đã giống nhau sau bước khởi tạo).
- Nếu muốn soft update: `for p_t, p in zip(target.parameters(), q.parameters()):
  p_t.data.mul_(1 − τ).add_(p.data, alpha=τ)` mỗi bước (không có trong code hiện tại).

## 7. Kiểm tra cần đạt (gợi ý cho `tests/test_dqn_agent.py`)

- Sau khi khởi tạo: mọi tham số của `target_network` bằng `q_network`.
- Sau khi cập nhật `q_network` nhưng chưa tới chu kỳ đồng bộ: tham số `target_network` không đổi.
- Tại bước chia hết cho `target_update_every`: tham số `target_network` bằng `q_network`.
- Với transition có `done = 1`: target bằng đúng `r` (không cộng `γ max Q_target(s', ·)`).
- Khi `use_target_network = False`: target thay đổi ngay sau mỗi lần cập nhật `q_network`.
