# Thuật toán

| Bước | Việc làm |
|---|---|
| 1 | Tạo mạng |
| 2 | Đưa batch state vào |
| 3 | Kiểm tra shape output (batch, số action) |

```mermaid
flowchart LR
A[state] --> B[Linear+ReLU] --> C[Q mỗi action]
```
