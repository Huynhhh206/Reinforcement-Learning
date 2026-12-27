# Phase 3 — So sánh Q-learning vs SARSA: Quy trình thực nghiệm

Phase này không có thuật toán mới — là quy trình **thực nghiệm so sánh** dùng lại
`src/agents/q_learning.py` và `src/agents/sarsa.py` (khung tại `src/experiments.py`).

## 1. Các bước thực hiện

### Bước 1 — Train cả hai thuật toán cùng điều kiện
- Cùng seed, cùng `episodes`, cùng `is_slippery` (chạy cả với `False` và `True`), cùng
  `alpha`, `gamma`, `epsilon_decay`.
- Lặp lại với nhiều seed trong `SEEDS = (0, 1, 2, 3, 4)`.

### Bước 2 — Vẽ learning curve chung
- Vẽ cả 2 đường Q-learning và SARSA trên **cùng một biểu đồ** (yêu cầu của đề), trục x = episode,
  trục y = reward (hoặc trung bình trượt 100).
- Nên vẽ thêm dải min–max hoặc trung bình ± std giữa các seed.

### Bước 3 — Thử nghiệm với `is_slippery=True`
- So sánh lại toàn bộ với môi trường ngẫu nhiên, quan sát thuật toán nào ổn định hơn (dao động ít
  hơn giữa các episode).

### Bước 4 — Thay đổi epsilon decay
- Chạy lại với các giá trị `epsilon_decay ∈ {0.99, 0.999, 0.9999}`, phân tích ảnh hưởng tới tốc
  độ hội tụ và độ ổn định của từng thuật toán.

### Bước 5 — Tổng hợp bảng so sánh định lượng
- Reward trung bình 100 episode cuối, tỉ lệ thắng, độ lệch chuẩn (độ ổn định), tốc độ hội tụ.
- Lưu kết quả vào `results/phase3_comparison/` (ví dụ CSV/JSON và ảnh PNG).

### Bước 6 — Trả lời 5 câu hỏi
- Điền câu trả lời dựa trên số liệu thật vào `qa.md` và báo cáo `reports/lab2_report.md`.

## 2. Bảng hoạt động (quy trình, không phải 1 thuật toán)

| Bước | Input | Output | Giải thích |
|---|---|---|---|
| Train song song | tham số chung, seed chung | 2 learning curve | Đảm bảo so sánh công bằng |
| Ghép biểu đồ | 2 danh sách reward | 1 biểu đồ có 2 đường | Yêu cầu trực tiếp của đề |
| Bật is_slippery | môi trường ngẫu nhiên | 2 learning curve mới | Kiểm chứng độ ổn định |
| Quét epsilon_decay | danh sách giá trị decay | nhiều cặp learning curve | Phân tích ảnh hưởng tốc độ khám phá |
| Tổng hợp bảng | tất cả kết quả trên | bảng số liệu | Căn cứ trả lời `qa.md` |

## 3. Mã giả quy trình

```
for is_slippery in [False, True]:
    for decay in [0.99, 0.999, 0.9999]:
        for seed in SEEDS:
            Q_ql, r_ql = train_q_learning(..., is_slippery, seed, decay)
            Q_sa, r_sa = train_sarsa(..., is_slippery, seed, decay)
            luu ket qua (reward, win_rate, stability)

tong_hop trung binh +- std theo (is_slippery, decay)
ve bieu do chung Q-learning vs SARSA
dien bang so sanh + qa.md
```

## 4. Sơ đồ luồng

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
    H --> I[Trả lời 5 câu hỏi — qa.md]
```

## 5. Khung kết quả cần ghi lại

| Thuật toán | is_slippery | epsilon_decay | Reward TB | Tỉ lệ thắng | Std (ổn định) |
|---|---|---|---|---|---|
| Q-learning | False | 0.999 | … | … | … |
| SARSA | False | 0.999 | … | … | … |
| Q-learning | True | 0.999 | … | … | … |
| SARSA | True | 0.999 | … | … | … |

## 6. Hàm khung cần hoàn thiện

- `src/experiments.py: run_comparison(is_slippery, seeds)` — train cả hai cùng tham số, nhiều
  seed, lưu vào `results/phase3_comparison/`.
- `src/experiments.py: run_epsilon_decay_sweep(decays=(0.99, 0.999, 0.9999))` — so sánh ảnh
  hưởng tốc độ giảm ε.
- `core/utils/metrics.py: win_rate, stability, summarize` — chỉ số tổng hợp.
- `core/utils/plotting.py: plot_comparison, plot_policy` — vẽ biểu đồ chung và heatmap chính sách.
