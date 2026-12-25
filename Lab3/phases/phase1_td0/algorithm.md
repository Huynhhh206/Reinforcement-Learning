# Thuật toán

| Bước | Việc làm |
|---|---|
| 1 | Rời rạc hoá state |
| 2 | Chạy episode theo policy cố định |
| 3 | TD(0): V(s) ← V(s) + α[r + γV(s') − V(s)] |
| 4 | MC: V(s) ← V(s) + α[G − V(s)] sau episode |
| 5 | Đo sai số so với V tham chiếu theo episode |

```mermaid
flowchart LR
A[state] --> B[action] --> C[r, s'] --> D[cập nhật V] --> A
```
