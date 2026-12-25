# Phase 1 — Q-Learning: Lý thuyết

## Overview
- Mục tiêu phase: cài đặt Q-learning (off-policy TD control) trên FrozenLake.
- Input: môi trường FrozenLake-v1 (is_slippery bật/tắt được).
- Output: Q-table đã học, learning curve, tỉ lệ thắng.
- Liên kết: thuật toán ở `algorithm.md`, code tại
  `../../src/q_learning.py`.

## Theory
- Q-table: ma trận |S| x |A|, mỗi ô là ước lượng giá trị hành động a tại
  trạng thái s.
- ε-greedy: xác suất ε chọn hành động ngẫu nhiên (explore), còn lại chọn
  hành động có Q lớn nhất (exploit).
- Vì sao Q-learning là off-policy: target dùng max_a' Q(s',a') — hành động
  TỐT NHẤT GIẢ ĐỊNH ở s', không phải hành động agent thực sự sẽ đi tiếp
  theo (làm rõ hơn khi so sánh SARSA ở Phase 2 và Phase 3).
