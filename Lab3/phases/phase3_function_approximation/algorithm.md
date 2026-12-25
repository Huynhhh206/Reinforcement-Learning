# Thuật toán

| Bước | Việc làm |
|---|---|
| 1 | Tạo mạng và thử forward |
| 2 | Lưu transition vào replay buffer đơn giản |
| 3 | Lấy batch, tính target (không lấy gradient) |
| 4 | Tính MSE, backpropagation |
| 5 | Vẽ loss và reward |

```mermaid
flowchart LR
A[state] --> B[Q-network] --> C[action] --> D[buffer] --> E[loss] --> B
```
