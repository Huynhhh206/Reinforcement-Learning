# Thuật toán

| Bước | Việc làm |
|---|---|
| 1 | Baseline DQN đầy đủ |
| 2 | Tắt replay |
| 3 | Tắt target network |
| 4 | Đổi lr, epsilon decay, batch size |
| 5 | Vẽ reward theo episode, loss theo iteration |

```mermaid
flowchart LR
A[cấu hình] --> B[train nhiều seed] --> C[đánh giá ε=0] --> D[bảng so sánh]
```
