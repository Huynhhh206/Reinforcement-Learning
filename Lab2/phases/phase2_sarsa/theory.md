# Phase 2 — SARSA: Lý thuyết

## 1. Overview
- **Mục tiêu:** cài đặt SARSA (on-policy TD control) trên `FrozenLake-v1`, dùng chung khung
  Q-table/ε-greedy với Phase 1 để so sánh công bằng.
- **Input:** môi trường FrozenLake (`is_slippery` bật/tắt được).
- **Output:** Q-table đã học, learning curve reward theo episode, tỉ lệ thắng khi đánh giá greedy.
- **Liên kết:** thuật toán ở `algorithm.md`, câu hỏi ở `qa.md`; code chạy được tại
  `../../src/agents/sarsa.py` (khung ở `../../src/sarsa.py`). So sánh trực tiếp với Q-learning ở
  `../phase3_comparison/`.

## 2. Ý tưởng của SARSA
- Tên SARSA đến từ chuỗi `(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})`: cập nhật cần biết cả trạng
  thái và hành động hiện tại lẫn trạng thái và **hành động kế tiếp**.
- Công thức cập nhật:

```
Q(s,a) ← Q(s,a) + α · [ r + γ · Q(s',a') − Q(s,a) ]
```

- Điểm khác Q-learning: thay `max_a' Q(s', a')` bằng `Q(s', a')` với `a'` là hành động **thực sự
  được chọn** theo cùng chính sách ε-greedy đang dùng để hành động.
- Vì `a'` phải được chọn **trước khi cập nhật** (và được tái sử dụng ở bước kế tiếp, không chọn
  lại), SARSA mới thực sự là on-policy.

## 3. On-policy là gì?
- **On-policy (SARSA):** chính sách dùng để hành động (behavior policy) và chính sách được đánh
  giá/cải thiện (target policy) là **một**. Agent đánh giá đúng chính sách nó đang chạy, bao gồm
  cả phần khám phá ngẫu nhiên do `ε`.
- **Off-policy (Q-learning):** behavior policy (ε-greedy) và target policy (greedy tối ưu giả
  định qua `max`) tách rời nhau.
- Hệ quả: giá trị Q của SARSA phản ánh chất lượng của chính sách ε-greedy hiện tại, còn
  Q-learning hướng tới giá trị của chính sách tham lam tối ưu.

## 4. Vì sao SARSA thường "an toàn" hơn Q-learning?
- Trong môi trường có trạng thái nguy hiểm (hố ở FrozenLake), SARSA tính `Q(s', a')` với `a'`
  có thể là hành động ngẫu nhiên (do ε-greedy). Nếu gần một trạng thái mà hành động ngẫu nhiên dễ
  dẫn tới hố, giá trị Q của đường đi sát hố đó bị kéo xuống — SARSA "biết sợ" chính sự ngẫu nhiên
  của nó.
- Q-learning luôn tính theo hành động tốt nhất giả định (`max`), bỏ qua khả năng chính nó sẽ hành
  động ngẫu nhiên khi thực thi, nên có xu hướng chọn đường đi sát mép nguy hiểm hơn — tối ưu hơn
  nhưng rủi ro hơn khi `ε` còn lớn hoặc môi trường trơn (`is_slippery=True`).
- **Lưu ý:** "SARSA an toàn hơn" là xu hướng lý thuyết. Trên FrozenLake 4x4 khác biệt có thể rất
  nhỏ và không phải lúc nào cũng rõ; chỉ kết luận theo số liệu thực nghiệm nhiều seed.

## 5. Khởi tạo, ε-greedy và suy giảm ε
- Q-table khởi tạo toàn 0 như Phase 1; `ε = 1.0` lúc đầu và giảm sau mỗi episode:
  `ε ← max(ε_min, ε · decay)`.
- Trong mỗi episode: reset `s`, chọn `a ~ ε-greedy(Q, s)` **trước vòng lặp**; sau mỗi bước chọn
  `a' ~ ε-greedy(Q, s')` rồi mới cập nhật.
- Cùng bộ siêu tham số và seed với Q-learning để so sánh công bằng ở Phase 3.

## 6. Hội tụ và lưu ý cài đặt
- SARSA cũng hội tụ về chính sách tối ưu trong điều kiện thăm đủ mọi cặp `(s, a)` và giảm `α`
  phù hợp (với on-policy, hội tụ về chính sách đang được đánh giá rồi dần về tối ưu khi `ε → 0`).
- Lỗi cài đặt phổ biến: chọn lại `a` mỗi vòng lặp thay vì tái sử dụng `a'` đã chọn (khi đó không
  còn đúng SARSA), hoặc cập nhật bằng `max Q(s', ·)` (khi đó thành Q-learning).
- Khi `s'` kết thúc (`terminated`), target `= r` (không bootstrap); về lý thuyết `truncated` vẫn
  bootstrap dù code CLI hiện tại gộp `done = terminated or truncated` như Phase 1.
