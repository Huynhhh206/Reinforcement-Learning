# Thuật toán

| Bước | Việc làm |
|---|---|
| 1 | Copy q_net sang target_net |
| 2 | Tính target bằng target_net |
| 3 | Train q_net |
| 4 | Mỗi N step: target_net ← q_net |

```mermaid
flowchart LR
A[q_net] -->|mỗi N step| B[target_net] --> C[target] --> A
```
