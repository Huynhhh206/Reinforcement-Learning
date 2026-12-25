# Phase 2 — SARSA: Thuật toán

## Các bước thực hiện (theo đúng văn phong đề bài)

### Bước 1. Khởi tạo môi trường
- Xác định số trạng thái |S| và số hành động |A|.

### Bước 2. Khởi tạo bảng Q
- Tạo Q-table kích thước |S| x |A|, gán tất cả giá trị ban đầu bằng 0.

### Bước 3. Thiết lập siêu tham số
- Learning rate α, discount factor γ, exploration rate ε, số episode huấn luyện.

### Bước 4. Khởi tạo mỗi episode
- Reset môi trường để nhận trạng thái ban đầu s.
- Chọn hành động a theo chính sách ε-greedy.

### Bước 5. Lặp cho đến khi kết thúc episode
- Thực hiện hành động a.
- Nhận phần thưởng r và trạng thái mới s'.
- Chọn hành động tiếp theo a' từ s' theo ε-greedy (**chọn TRƯỚC khi cập
  nhật** — khác Q-learning, đây là điểm kỹ thuật dễ cài sai nhất).
- Cập nhật Q-value theo công thức SARSA.
- Cập nhật trạng thái và hành động: s ← s', a ← a'.

### Bước 6. Kết thúc episode
- Lặp lại quá trình cho đến khi đạt số episode yêu cầu.

### Bước 7. Đánh giá chính sách
- Chọn hành động theo giá trị Q lớn nhất.
- Quan sát tổng reward và hiệu suất agent.

## Công thức cập nhật
Q(s,a) ← Q(s,a) + α · [r + γ · Q(s',a') − Q(s,a)]

So với Q-learning: thay `max_a' Q(s',a')` bằng `Q(s',a')` với a' là hành
động **đã chọn sẵn theo ε-greedy**, không phải hành động tốt nhất.

## Bảng hoạt động

| Bước | Input | Output | Giải thích |
|---|---|---|---|
| Khởi tạo | \|S\|, \|A\| | Q-table = 0 | Giống Q-learning |
| Reset episode | môi trường | state `s`, action `a` (chọn sẵn) | SARSA chọn `a` ngay từ đầu episode, khác Q-learning |
| Step | `a` | `r, s', done` | Môi trường phản hồi |
| Chọn action kế | `s'`, Q-table, `ε` | action `a'` | **Chọn trước khi update**, theo cùng policy đang chạy |
| Cập nhật Q | `s,a,r,s',a'` | `Q(s,a)` mới | Dùng Q(s',a') thật, không phải max |
| Chuyển bước | `s', a'` | `s←s', a←a'` | Mang luôn `a'` đã chọn sang vòng lặp sau, không chọn lại |
| Giảm ε | `ε`, episode | `ε` mới | Giống Q-learning |

## Sơ đồ luồng

```mermaid
flowchart TD
    A[Khởi tạo Q-table = 0, ε = 1.0] --> B[Reset môi trường, nhận s]
    B --> C0[Chọn action a theo ε-greedy]
    C0 --> F[Step: nhận r, s', done]
    F --> C1[Chọn action a' từ s' theo ε-greedy]
    C1 --> G["Cập nhật Q(s,a) bằng Q(s',a') THẬT (on-policy)"]
    G --> H{done?}
    H -->|chưa| I["s ← s', a ← a'"] --> F
    H -->|rồi| J[Giảm ε] --> K{còn episode?}
    K -->|còn| B
    K -->|hết| L[Kết thúc — Q-table hội tụ]
```

So với sơ đồ Q-learning (Phase 1): điểm khác là **action a' được chọn ngay
sau khi step, trước khi quay lại đầu vòng lặp** — không chọn lại action từ
đầu mỗi vòng như Q-learning.
