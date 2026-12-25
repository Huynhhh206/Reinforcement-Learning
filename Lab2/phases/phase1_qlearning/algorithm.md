# Phase 1 — Q-Learning: Thuật toán

## Các bước thực hiện (theo đúng văn phong đề bài)

### Bước 1 — Khởi tạo
- Q-table = ma trận toàn số 0, kích thước |S| x |A|.
- ε = 1.0 (khám phá nhiều lúc đầu).

### Bước 2 — Huấn luyện
Lặp qua nhiều episode:
1. Reset môi trường.
2. Chọn hành động theo ε-greedy.
3. Nhận (s', r).
4. Cập nhật Q-table.
5. Lặp đến khi kết thúc episode.
6. Giảm ε sau mỗi episode.

### Kết quả cần đạt được
- Agent học được đường đi tối ưu.
- Q-table hội tụ.
- Tỉ lệ thắng tăng dần theo số episode.

## Công thức cập nhật
Q(s,a) ← Q(s,a) + α · [r + γ · max_{a'} Q(s',a') − Q(s,a)]

α (learning rate), γ (discount factor), r (reward tức thời),
max_a' Q(s',a') (giá trị tốt nhất giả định từ s' — phần làm nên tính
off-policy).

## Bảng hoạt động (tóm tắt Bước 1-2 ở dạng tra cứu nhanh)

| Bước | Input | Output | Giải thích |
|---|---|---|---|
| Khởi tạo | \|S\|, \|A\| | Q-table = 0 | Chưa biết gì về môi trường |
| Reset episode | môi trường | state `s` | Mỗi episode bắt đầu lại từ START |
| Chọn action | `s`, Q-table, `ε` | action `a` | ε-greedy |
| Step | `a` | `r, s', done` | Môi trường phản hồi |
| Cập nhật Q | `s,a,r,s'` | `Q(s,a)` mới | Công thức trên |
| Giảm ε | `ε`, episode | `ε` mới | `ε ← max(ε_min, ε·decay)` |

## Sơ đồ luồng

```mermaid
flowchart TD
    A[Khởi tạo Q-table = 0, ε = 1.0] --> B[Reset môi trường, nhận state s]
    B --> C{Chọn action theo ε-greedy}
    C -->|explore ε| D[Action ngẫu nhiên]
    C -->|exploit 1-ε| E[Action = argmax Q s,·]
    D --> F[Step: nhận r, s', done]
    E --> F
    F --> G[Cập nhật Q theo công thức off-policy]
    G --> H{done?}
    H -->|chưa| I[s ← s'] --> C
    H -->|rồi| J[Giảm ε] --> K{còn episode?}
    K -->|còn| B
    K -->|hết| L[Kết thúc — Q-table hội tụ]
```
