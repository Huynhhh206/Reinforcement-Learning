# Phase 1 — Q-learning: Lý thuyết

## 1. Overview
- **Mục tiêu:** cài đặt Q-learning (off-policy TD control) trên `FrozenLake-v1`.
- **Input:** môi trường FrozenLake (`is_slippery` bật/tắt được, bản đồ `4x4` hoặc `8x8`).
- **Output:** Q-table `|S| × |A|` đã học, learning curve reward theo episode, tỉ lệ thắng khi đánh giá greedy.
- **Liên kết:** thuật toán và mã giả ở `algorithm.md`; câu hỏi ôn tập ở `qa.md`; code chạy được tại
  `../../src/agents/q_learning.py` (khung ở `../../src/q_learning.py`).

## 2. Môi trường FrozenLake
- Không gian trạng thái rời rạc, hữu hạn: bản 4x4 có 16 trạng thái, bản 8x8 có 64 trạng thái.
- Không gian hành động: 4 hành động `0 = trái`, `1 = xuống`, `2 = phải`, `3 = lên`.
- Thưởng thưa: `+1` khi tới đích `G`, `0` cho mọi bước khác (kể cả rơi xuống hố `H`).
- Episode kết thúc khi tới `G` hoặc rơi xuống `H`, hoặc khi bị cắt do giới hạn bước.
- Khi `is_slippery=True`, agent trượt sang hướng khác với xác suất đáng kể, nên cùng một
  hành động có thể dẫn tới nhiều trạng thái kế tiếp.

## 3. Q-table và hàm giá trị hành động
- Q-table là ma trận `|S| × |A|`, mỗi ô `Q(s, a)` là ước lượng reward kỳ vọng chiết khấu khi
  chọn hành động `a` tại trạng thái `s` rồi tiếp tục theo chính sách tối ưu.
- Ban đầu chưa biết gì về môi trường nên khởi tạo `Q(s, a) = 0` cho mọi cặp `(s, a)`.
- Mục tiêu của Q-learning là xấp xỉ hàm giá trị hành động tối ưu `Q*(s, a)` thỏa phương trình
  tối ưu Bellman:

```
Q*(s, a) = E[ r + γ · max_a' Q*(s', a') | s, a ]
```

## 4. Cập nhật TD và tính off-policy
Công thức cập nhật:

```
Q(s,a) ← Q(s,a) + α · [ r + γ · max_a' Q(s',a') − Q(s,a) ]
```

- `α` (learning rate): mức độ tin vào target mới so với giá trị cũ.
- `γ` (discount factor): tầm quan trọng của reward tương lai.
- `r + γ · max_a' Q(s', a')` là **TD target**; phần trong ngoặc vuông là **TD error**.
- Nếu `s'` là trạng thái kết thúc (`terminated`), không bootstrap: target `= r`. Với `truncated`
  (cắt do giới hạn bước), về lý thuyết vẫn bootstrap vì trạng thái chưa kết thúc thật sự.
- **Vì sao off-policy:** hành động dùng để tương tác với môi trường (behavior policy, ε-greedy)
  có thể khác với hành động được dùng để tính target (target policy, luôn chọn `argmax` giả định
  qua `max`). Agent có thể học giá trị của chính sách tối ưu ngay cả khi đang khám phá ngẫu nhiên,
  kể cả khi dữ liệu được sinh bởi chính sách khác.
- Hệ quả: Q-learning học khá "táo bạo" vì luôn tin rằng ở `s'` mình sẽ chọn hành động tốt nhất,
  bỏ qua việc thực tế đôi khi vẫn đi ngẫu nhiên do ε.

## 5. Chính sách ε-greedy và suy giảm ε
- Với xác suất `ε`, chọn action ngẫu nhiên đều (khám phá — exploration).
- Với xác suất `1 − ε`, chọn action có Q lớn nhất (khai thác — exploitation).
- Khi nhiều action đồng điểm (ví dụ Q-table toàn 0 lúc đầu), cần chọn ngẫu nhiên trong số các
  action tốt nhất thay vì `np.argmax` luôn trả về action 0.
- `ε` bắt đầu lớn (`1.0`) để khám phá môi trường, sau đó giảm dần sau mỗi episode:
  `ε ← max(ε_min, ε · decay)` với `ε_min = 0.01`. Cuối quá trình, agent chủ yếu khai thác
  chính sách đã học.

## 6. Hội tụ và các yếu tố ảnh hưởng
- Với mọi cặp `(s, a)` được thăm vô hạn lần và `α` giảm phù hợp, Q-learning hội tụ về `Q*`
  (điều kiện lý thuyết trong môi trường hữu hạn).
- `α` quá lớn → Q dao động mạnh; `α` quá nhỏ → học chậm.
- `γ` gần 1 → coi trọng reward tương lai (phù hợp FrozenLake vì reward chỉ có ở cuối episode);
  `γ` nhỏ → agent thiển cận.
- `epsilon_decay` quyết định tốc độ chuyển từ khám phá sang khai thác; giảm quá nhanh dễ kẹt ở
  chính sách chưa tốt, giảm quá chậm làm learning curve tăng muộn.
- Reward thưa của FrozenLake khiến learning curve dao động và cần nhiều episode (hàng nghìn)
  trước khi thấy tỉ lệ thắng tăng rõ.

## 7. Đánh giá chính sách
- Sau huấn luyện, đánh giá bằng chính sách tham lam `a = argmax_a Q(s, a)` (`ε = 0`), không cập
  nhật Q-table, chạy nhiều episode và đo tỉ lệ thắng, reward trung bình.
- Vì môi trường ngẫu nhiên (đặc biệt `is_slippery=True`) và seed ảnh hưởng lớn, cần chạy nhiều
  seed trước khi kết luận ở Phase 3.
