# Phase 2 — SARSA: Lý thuyết

## Overview
- Mục tiêu phase: cài đặt SARSA (on-policy TD control) trên FrozenLake,
  dùng chung Q-table/ε-greedy framework với Phase 1 để so sánh công bằng.
- Input: môi trường FrozenLake-v1 (is_slippery bật/tắt được).
- Output: Q-table đã học, learning curve.
- Liên kết: thuật toán ở `algorithm.md`, code tại
  `../../src/sarsa.py`. So sánh trực tiếp với Q-learning ở
  `../phase3_comparison/`.

## Theory
- SARSA là on-policy: target dùng Q(s', a') với a' là hành động THỰC SỰ
  agent sẽ thực hiện ở bước tiếp theo — được chọn theo cùng chính sách
  ε-greedy đang dùng để hành động (không phải hành động tốt nhất giả định
  như Q-learning).
- Vì SARSA "nhìn thấy" cả phần khám phá ngẫu nhiên của chính nó trong ước
  lượng giá trị, nó có xu hướng học policy "an toàn" hơn ở các môi trường
  có trạng thái nguy hiểm (sẽ phân tích sâu hơn ở Phase 3 — câu hỏi 4 đề bài).
- Khác biệt cốt lõi với Q-learning: Q-learning tách rời hành vi thăm dò
  (behavior) khỏi hành vi đang được đánh giá/cải thiện (target); SARSA thì
  hai thứ đó là một — đây chính là định nghĩa on-policy vs off-policy.
