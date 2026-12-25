# Thuật toán

| Bước | Việc làm |
|---|---|
| 1 | Lưu (s, a, r) vào buffer |
| 2 | Đủ n bước thì tính G = r_t + … + γ^(n−1) r_(t+n−1) + γ^n max Q(s_(t+n), a) |
| 3 | Q(s_t,a_t) ← Q + α[G − Q] |
| 4 | Hết episode: xử lý các bước còn lại trong buffer |
| 5 | So sánh n = 1, 3, 5 |

```mermaid
flowchart LR
A[bước mới] --> B[buffer] --> C[n-step return] --> D[cập nhật Q]
```
