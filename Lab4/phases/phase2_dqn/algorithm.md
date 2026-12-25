# Thuật toán

| Bước | Việc làm |
|---|---|
| 1 | Chọn action ε-greedy |
| 2 | Thực hiện, nhận r, s' |
| 3 | Tính target |
| 4 | Tính loss, backpropagation |
| 5 | Giảm ε |

```mermaid
flowchart LR
A[state] --> B[ε-greedy] --> C[step] --> D[loss] --> E[update] --> A
```
