# Thuật toán Phase 3: Experience Replay

## 1. Mục tiêu

Lưu trữ các transition `(s, a, r, s', done)` vào `ReplayBuffer` có giới hạn kích thước và huấn luyện
mạng trên các mini-batch lấy ngẫu nhiên thay vì trên từng transition vừa thu được.

## 2. Khởi tạo

```python
buffer = ReplayBuffer(capacity=10000, seed=seed)
```

- `capacity`: số transition tối đa (mặc định 10 000).
- `seed`: seed cho `random.Random` dùng khi sample.

## 3. Các bước thực hiện

| Bước | Việc làm | Chi tiết |
|---|---|---|
| 1 | Thu thập transition | `obs, action, reward, next_obs, done` từ `env.step` |
| 2 | Push vào buffer | `buffer.push(obs, action, reward, next_obs, float(done))`; nếu đầy tự loại phần tử cũ nhất |
| 3 | Kiểm tra điều kiện | `can_train = len(buffer) >= batch_size` (warm-up nếu chưa đủ) |
| 4 | Sample mini-batch | `states, actions, rewards, next_states, dones = buffer.sample(batch_size)` |
| 5 | Chuyển sang tensor | `states/next_states/rewards/dones`: float32; `actions`: int64; cùng `device` |
| 6 | Tính target & loss | `y = r + γ max_a' Q_target(s',a') (1−done)`; `loss = MSE(Q(s,a), y)` |
| 7 | Cập nhật mạng | `optimizer.zero_grad(); loss.backward(); optimizer.step()` |
| 8 | Lặp lại đến hết episode | Mỗi bước môi trường cặp với tối đa một lần cập nhật |

## 4. Mã giả

```
Khởi tạo buffer ← ReplayBuffer(capacity, seed)

for mỗi bước môi trường:
    quan sát s, chọn a bằng ε-greedy
    thực hiện a → s', r, done

    buffer.push(s, a, r, s', float(done))

    nếu len(buffer) >= batch_size:
        batch ← buffer.sample(batch_size)
        states, actions, rewards, next_states, dones ← batch

        q ← Q_θ(states).gather(actions)
        với no_grad:
            next_q ← max_{a'} Q_target(next_states, a')
            y ← rewards + γ · next_q · (1 − dones)
        loss ← mean((q − y)²)
        Adam step trên θ

    s ← s'
```

## 5. Luồng dữ liệu

```mermaid
flowchart LR
    A["transition (s, a, r, s', done)"] --> B["ReplayBuffer<br/>deque maxlen=capacity"]
    B -->|"len >= batch_size"| C["sample(batch_size)<br/>ngẫu nhiên"]
    C --> D["states (B, d)<br/>actions (B,)<br/>..."]
    D --> E["Tính Q, target, loss"]
    E --> F["Cập nhật Q_θ"]
    B -->|"khi đầy: loại cũ nhất"| B
```

## 6. Ánh xạ code

| Thành phần | Vị trí |
|---|---|
| Lớp buffer | `src/buffer/replay_buffer.py: ReplayBuffer` |
| Khởi tạo | `train_dqn`: `ReplayBuffer(capacity=buffer_capacity, seed=seed)` |
| Push | trong vòng `while not done`: `buffer.push(...)` |
| Điều kiện | `can_train = len(buffer) >= batch_size` |
| Sample | `buffer.sample(batch_size)` trả 5 NumPy arrays |
| Cờ tắt | `--no-replay` → `use_replay=False`, train online trên batch 1 |

## 7. Kiểm tra cần đạt

- `len(buffer)` không bao giờ vượt quá `capacity` sau khi push nhiều hơn `capacity` phần tử.
- Các phần tử cũ nhất bị loại trước (FIFO).
- `sample(batch_size)` trả đúng 5 mảng, kích thước dòng đầu = `batch_size`:
  - `states`: `(B, state_dim)`, float32
  - `actions`: `(B,)`, int64
  - `rewards`: `(B,)`, float32
  - `next_states`: `(B, state_dim)`, float32
  - `dones`: `(B,)`, float32
- Cùng seed → cùng kết quả sample (tái lập được).
- Khi `batch_size > len(buffer)`, `random.sample` sẽ ném `ValueError` → phải kiểm tra `len(buffer)` trước.

## 8. Lưu ý triển khai

- Nên `push` bản sao/array ổn định của `obs` và `next_obs` để tránh bị sửa ngoài ý muốn
  (NumPy array được copy ngầm khi tạo array trong `sample`).
- `done` phải là số (`0.0`/`1.0`) để nhân trực tiếp với tensor `next_q`.
- Trong code hiện tại, mỗi bước chỉ sample một batch; có thể tăng số lần cập nhật/bước
  (update-to-data ratio) nếu muốn học nhanh hơn nhưng tốn thời gian tính toán.
- `core/memory/replay_buffer.py` là khung; bản hoàn chỉnh nằm ở `src/buffer/replay_buffer.py`.
