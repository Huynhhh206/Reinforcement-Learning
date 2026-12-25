# Phase 3 — So sánh Q-learning vs SARSA: Lý thuyết

## Overview
- Mục tiêu phase: so sánh trực tiếp 2 thuật toán đã cài ở Phase 1, 2 trên
  cùng điều kiện (cùng seed, cùng tham số), đặc biệt khi môi trường ngẫu
  nhiên (is_slippery=True).
- Input: kết quả train của Phase 1 và Phase 2 (hoặc train lại đồng thời).
- Output: 1 biểu đồ chung, 1 bảng so sánh định lượng, trả lời 5 câu hỏi đề bài.
- Liên kết: `algorithm.md` (quy trình so sánh), `qa.md` (5 câu hỏi bắt buộc).

## Theory — On-policy vs Off-policy
- **Off-policy (Q-learning)**: policy dùng để **hành động** (behavior
  policy, ε-greedy) khác với policy được **đánh giá/cải thiện** (target
  policy, policy tối ưu giả định qua max). Agent có thể học từ dữ liệu do
  một policy khác sinh ra.
- **On-policy (SARSA)**: hai policy đó là MỘT — agent chỉ đánh giá đúng
  chính policy nó đang dùng để hành động (bao gồm cả phần ngẫu nhiên ε).

## Vì sao SARSA thường "an toàn" hơn Q-learning
Trong môi trường có trạng thái nguy hiểm (hố ở FrozenLake), SARSA tính
Q(s',a') với a' có thể là hành động ngẫu nhiên (do ε-greedy), nên nếu gần
một trạng thái mà hành động ngẫu nhiên dễ dẫn tới hố, giá trị Q của đường
đi sát hố đó bị kéo xuống — SARSA "biết sợ" chính sự ngẫu nhiên của nó.
Q-learning thì luôn tính theo hành động TỐT NHẤT giả định (max), bỏ qua
khả năng chính nó sẽ hành động ngẫu nhiên lúc thực thi, nên có xu hướng
chọn đường đi sát mép nguy hiểm hơn, tối ưu hơn nhưng rủi ro hơn khi ε còn
lớn hoặc môi trường slippery.

Lưu ý: "SARSA an toàn hơn" là xu hướng lý thuyết. Trên FrozenLake khác biệt có thể rất nhỏ, chỉ kết luận theo số liệu nhiều seed.
