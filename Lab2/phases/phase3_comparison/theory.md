# Phase 3 — So sánh Q-learning vs SARSA: Lý thuyết

## 1. Overview
- **Mục tiêu:** so sánh trực tiếp hai thuật toán đã cài ở Phase 1, 2 trên cùng điều kiện (cùng
  seed, cùng tham số), đặc biệt khi môi trường ngẫu nhiên (`is_slippery=True`).
- **Input:** kết quả train của Phase 1 và Phase 2 (hoặc train lại đồng thời trong cùng script).
- **Output:** 1 biểu đồ chung, 1 bảng so sánh định lượng, trả lời 5 câu hỏi đề bài.
- **Liên kết:** `algorithm.md` (quy trình so sánh), `qa.md` (5 câu hỏi bắt buộc), code khung
  `../../src/experiments.py`.

## 2. On-policy vs Off-policy
- **Off-policy (Q-learning):** policy dùng để **hành động** (behavior policy, ε-greedy) khác với
  policy được **đánh giá/cải thiện** (target policy, policy tối ưu giả định qua `max`). Agent có
  thể học từ dữ liệu do một policy khác sinh ra.
- **On-policy (SARSA):** hai policy đó là MỘT — agent chỉ đánh giá đúng chính policy nó đang dùng
  để hành động (bao gồm cả phần ngẫu nhiên `ε`).

```
Q-learning: Q(s,a) ← Q(s,a) + α · [r + γ · max_a' Q(s', a') − Q(s,a)]
SARSA:      Q(s,a) ← Q(s,a) + α · [r + γ · Q(s', a') − Q(s,a)]   với a' ~ ε-greedy
```

## 3. Vì sao SARSA thường "an toàn" hơn Q-learning
- Trong môi trường có trạng thái nguy hiểm (hố ở FrozenLake), SARSA tính `Q(s', a')` với `a'` có
  thể là hành động ngẫu nhiên (do ε-greedy), nên nếu gần một trạng thái mà hành động ngẫu nhiên dễ
  dẫn tới hố, giá trị Q của đường đi sát hố đó bị kéo xuống — SARSA "biết sợ" chính sự ngẫu nhiên
  của nó.
- Q-learning luôn tính theo hành động TỐT NHẤT giả định (`max`), bỏ qua khả năng chính nó sẽ hành
  động ngẫu nhiên lúc thực thi, nên có xu hướng chọn đường đi sát mép nguy hiểm hơn — tối ưu hơn
  nhưng rủi ro hơn khi `ε` còn lớn hoặc môi trường slippery.
- Lưu ý: "SARSA an toàn hơn" là xu hướng lý thuyết. Trên FrozenLake khác biệt có thể rất nhỏ;
  chỉ kết luận theo số liệu nhiều seed.

## 4. Các yếu tố khi so sánh công bằng
- **Cùng seed và cùng tham số:** cùng `episodes`, `alpha`, `gamma`, `epsilon_start/min/decay`,
  `is_slippery`; seed điều khiển cả reset môi trường lẫn random action.
- **Nhiều seed:** một seed không đủ kết luận vì FrozenLake có ngẫu nhiên (đặc biệt khi trơn).
  `config/settings.py` dùng `SEEDS = (0, 1, 2, 3, 4)`; báo cáo trung bình ± độ lệch chuẩn.
- **Chỉ số định lượng:**
  - Reward trung bình (100 episode cuối).
  - Tỉ lệ thắng: tỉ lệ episode có reward > 0.
  - Độ ổn định: độ lệch chuẩn reward các episode cuối (dao động thấp = ổn định hơn).
  - Tốc độ hội tụ: số episode để đường trung bình trượt đạt một ngưỡng (ví dụ ≥ 0.7).
- **Biểu đồ chung:** vẽ cả Q-learning và SARSA trên cùng một biểu đồ (đường trung bình trượt) để
  so sánh trực quan.

## 5. Ảnh hưởng của `is_slippery` và `epsilon_decay`
- `is_slippery=False`: môi trường xác định; cả hai thuật toán thường học tốt đường đi tối ưu,
  khác biệt nhỏ. Khác biệt về triết lý ít lộ rõ.
- `is_slippery=True`: hành động bị trượt ngẫu nhiên; chính sách thận trọng của SARSA có thể ổn
  định hơn, trong khi Q-learning có thể học đường đi "tối ưu" nhưng ít an toàn hơn dưới khám phá.
- `epsilon_decay`:
  - Nhỏ (0.99): `ε` giảm nhanh, khai thác sớm, có thể chưa khám phá đủ.
  - Lớn (0.9999): khám phá lâu, học chậm nhưng tránh kẹt cục bộ tốt hơn.
  - Giá trị 0.999 là điểm cân bằng mặc định.
- Khi so sánh cần giữ cố định các yếu tố khác, chỉ thay đổi một yếu tố mỗi lần.

## 6. Giới hạn của kết luận
- FrozenLake 4x4 đơn giản, chênh lệch giữa hai thuật toán có thể nhỏ và phụ thuộc seed.
- Kết quả nên trình bày kèm biểu đồ, bảng số liệu trung bình nhiều seed, không chỉ nhận xét định
  tính; mọi nhận định cần dẫn số liệu từ `results/phase3_comparison/`.
