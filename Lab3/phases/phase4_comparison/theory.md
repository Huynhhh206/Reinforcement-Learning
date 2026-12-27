# Phase 4: So sánh tổng hợp

## 1. Overview
- **Mục tiêu:** gom kết quả của Phase 1–3, đặt cạnh nhau theo tiêu chí phù hợp để rút ra kết luận
  về các phương pháp TD/MC, n-step Q-learning và Q-function approximation.
- **Input:** kết quả Phase 1 (`V_TD`, `V_MC`, sai số theo episode), Phase 2 (reward n-step với
  `n = 1, 3, 5`), Phase 3 (reward, loss của Q-network), cùng môi trường `CartPole-v1`.
- **Output:** bảng so sánh định lượng và kết luận trong `reports/report.md`; dữ liệu lưu ở
  `results/phase4_comparison/`.
- **Liên kết:** quy trình ở `algorithm.md`, câu hỏi ở `qa.md`; code khung dữ liệu tại
  `../../src/utils/plotting.py`, `../../core/utils/metrics.py`.

## 2. Nguyên tắc so sánh công bằng
- **Cùng môi trường:** đều dùng `CartPole-v1`.
- **Cùng số episode và ngân sách tương tác:** cấu hình chung `EPISODES = 500`, `GAMMA = 0.99`,
  `SEEDS = (0, 1, 2)`. Lưu ý Phase 3 script mặc định 300 episode nếu chạy CLI — khi so sánh nên
  đặt cùng số episode hoặc ghi rõ cấu hình.
- **Nhiều seed:** kết quả báo cáo trung bình ± độ lệch chuẩn, không kết luận từ một seed.
- **Đúng loại bài toán:**
  - TD(0) và Monte Carlo ở Phase 1 là **prediction** dưới policy random cố định → đo bằng sai số
    giá trị `|V_TD − V_MC|`, không so reward với thuật toán control.
  - n-step Q-learning (Phase 2) và Q-network (Phase 3) là **control** → so reward, độ ổn định,
    tốc độ học.

## 3. Các trục so sánh chính
- **TD(0) vs Monte Carlo:**
  - TD(0) online, bootstrap, bias cao hơn nhưng variance thấp, hội tụ nhanh.
  - MC offline theo episode, không bootstrap, variance cao, ổn định kém hơn.
  - Sai số `|V_TD − V_MC|` trung bình trên state đã ghé thăm giảm dần theo episode nếu cả hai hội
    tụ về cùng `V^π` trên lưới rời rạc.
- **n-step Q-learning (n = 1, 3, 5):**
  - So reward trung bình 50 episode cuối và độ lệch chuẩn các episode cuối.
  - `n = 1`: ổn định nhưng lan reward chậm; `n = 3` thường cân bằng; `n = 5` lan nhanh hơn nhưng
    variance cao hơn.
  - Kết luận phụ thuộc seed/thiết kế, cần số liệu thực tế từ `results/plots/nstep{n}_curve.png`.
- **Q-table (state rời rạc hoá) vs Q-network (state liên tục):**
  - Q-table: đơn giản, hội tụ ổn định hơn trên bộ bin nhỏ, nhưng mất thông tin/không tổng quát.
  - Q-network: dùng trực tiếp state liên tục, tổng quát hoá, nhưng học kém ổn định khi chưa có
    replay buffer + target network (Lab 4); loss/reward thường dao động.
  - Tốc độ học: Q-table nhanh trên bài toán nhỏ; Q-network cần nhiều mẫu hơn nhưng mở rộng tốt
    cho state phức tạp.

## 4. Hạn chế của so sánh
- CartPole có reward khá dày (`+1` mỗi bước) nên khác biệt bias–variance giữa các phương pháp dễ
  bị lu mờ so với môi trường reward thưa.
- Quy mô thí nghiệm nhỏ (vài trăm episode, 3 seed) nên chỉ mang tính minh hoạ xu hướng; để kết
  luận mạnh cần nhiều episode/seed hơn, kiểm định thống kê và cấu hình giống hệt nhau.
- Kết quả Q-network phụ thuộc mạnh vào `lr`, kiến trúc, số episode; không có replay/target
  network nên dễ dao động — phù hợp để giải thích động cơ của Lab 4.
