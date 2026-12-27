# Thuật toán Phase 1: Q-network

## 1. Mục tiêu

Khởi tạo mạng `QNetwork(state_dim, n_actions)` và xác nhận: với một batch state đầu vào,
mạng trả về đúng ma trận Q-value có shape `(batch_size, n_actions)`.

## 2. Các bước thực hiện

| Bước | Việc làm | Chi tiết / shape |
|---|---|---|
| 1 | Xác định `state_dim`, `n_actions` từ môi trường | `env.observation_space.shape[0]`, `env.action_space.n` |
| 2 | Tạo mạng | `QNetwork(state_dim, n_actions, hidden_dim=128)`, chuyển lên `device` (CUDA nếu có) |
| 3 | Chuẩn bị batch state | Tensor float32 shape `(B, state_dim)` |
| 4 | Forward pass | `q_values = q_network(states)` |
| 5 | Kiểm tra shape output | `q_values.shape == (B, n_actions)` |
| 6 | Chọn action tham lam | `action = torch.argmax(q_values, dim=1)` (batch) hoặc `.item()` (1 state) |

## 3. Mã giả

```
function QNetwork(state_dim, n_actions, hidden=128):
    net = Sequential(
        Linear(state_dim, hidden),
        ReLU(),
        Linear(hidden, hidden),
        ReLU(),
        Linear(hidden, n_actions)
    )

function forward(states):          # states: (B, state_dim)
    return net(states)             # output: (B, n_actions)
```

Ví dụ sử dụng:

```python
import torch
from src.networks.q_network import QNetwork

state_dim, n_actions, batch = 4, 2, 8
q_net = QNetwork(state_dim, n_actions)
states = torch.randn(batch, state_dim)
q_values = q_net(states)
assert q_values.shape == (batch, n_actions)

best_actions = q_values.argmax(dim=1)   # shape (batch,)
```

## 4. Luồng xử lý

```mermaid
flowchart LR
    A["state (B, d)"] --> B["Linear d→128 + ReLU"]
    B --> C["Linear 128→128 + ReLU"]
    C --> D["Linear 128→|A|"]
    D --> E["Q(s, ·) (B, |A|)"]
    E --> F["argmax → action"]
```

## 5. Kiểm tra cần đạt

- `q_values.shape == (batch_size, n_actions)`.
- `q_values.dtype == torch.float32` khi input là float32.
- `q_values.requires_grad == True` khi mạng ở chế độ train và input không `detach` (phục vụ backprop ở Phase 2).
- Khi đánh giá: bọc `with torch.no_grad():` để tiết kiệm bộ nhớ và tăng tốc.

## 6. Ghi chú triển khai

- `src/networks/q_network.py` là bản cài đặt hoàn chỉnh; `core/networks/q_network.py` mới là khung.
- Không đặt activation ở lớp cuối để Q-value không bị giới hạn miền giá trị.
- Mọi phép tính trong vòng lặp train cần đưa tensor lên cùng `device` với mạng:
  `torch.as_tensor(x, dtype=torch.float32, device=device)`.
