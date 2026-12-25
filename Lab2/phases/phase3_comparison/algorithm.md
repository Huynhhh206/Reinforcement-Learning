# Phase 3 — So sánh Q-learning vs SARSA: Quy trình thực nghiệm

Phase này không có thuật toán mới — là quy trình **thực nghiệm so sánh**
dùng lại `src/q_learning.py` và `src/sarsa.py`.

## Các bước thực hiện

### Bước 1 — Train cả hai thuật toán cùng điều kiện
- Cùng seed, cùng episodes, cùng is_slippery (chạy cả với False và True).

### Bước 2 — Vẽ learning curve chung
- Vẽ cả 2 đường Q-learning và SARSA trên **cùng một biểu đồ** (yêu cầu
  Bài 2 của đề), trục x = episode, trục y = reward (hoặc trung bình trượt).

### Bước 3 — Thử nghiệm với is_slippery=True
- So sánh lại toàn bộ với môi trường ngẫu nhiên, quan sát agent nào ổn
  định hơn (dao động ít hơn giữa các episode).

### Bước 4 — Thay đổi epsilon decay
- Chạy lại với 2-3 giá trị epsilon_decay khác nhau (vd 0.99, 0.999, 0.9999),
  phân tích ảnh hưởng tới tốc độ hội tụ và độ ổn định của từng thuật toán.

### Bước 5 — Tổng hợp bảng so sánh định lượng
- reward trung bình, tỉ lệ thắng, độ lệch chuẩn (độ ổn định), tốc độ hội tụ.

## Bảng hoạt động (quy trình, không phải 1 thuật toán)

| Bước | Input | Output | Giải thích |
|---|---|---|---|
| Train song song | tham số chung, seed chung | 2 learning curve | Đảm bảo so sánh công bằng |
| Ghép biểu đồ | 2 danh sách reward | 1 Chart.js có 2 đường | Yêu cầu trực tiếp của đề |
| Bật is_slippery | môi trường ngẫu nhiên | 2 learning curve mới | Kiểm chứng độ ổn định |
| Quét epsilon_decay | danh sách giá trị decay | nhiều cặp learning curve | Phân tích ảnh hưởng tốc độ khám phá |
| Tổng hợp bảng | tất cả kết quả trên | bảng số liệu | Căn cứ trả lời `qa.md` |

## Sơ đồ luồng

```mermaid
flowchart TD
    A[Chọn seed, episodes, is_slippery, epsilon_decay chung] --> B1[Train Q-learning]
    A --> B2[Train SARSA]
    B1 --> C[Ghép 2 learning curve lên 1 biểu đồ]
    B2 --> C
    C --> D{is_slippery?}
    D -->|False đã xong| E[Lặp lại toàn bộ với is_slippery=True]
    D -->|True vừa xong| F[So sánh độ ổn định 2 trường hợp]
    E --> F
    F --> G[Quét nhiều epsilon_decay]
    G --> H[Tổng hợp bảng so sánh định lượng]
    H --> I[Trả lời 5 câu hỏi - qa.md]
```
