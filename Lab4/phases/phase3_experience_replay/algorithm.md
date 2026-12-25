# Thuật toán

| Bước | Việc làm |
|---|---|
| 1 | Push transition |
| 2 | Chờ đủ batch |
| 3 | Sample batch |
| 4 | Train theo batch |

```mermaid
flowchart LR
A[transition] --> B[buffer] --> C[batch] --> D[train]
```
