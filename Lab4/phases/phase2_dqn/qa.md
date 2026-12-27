# Câu hỏi ôn tập Phase 2: DQN cơ bản

## Câu 1
**Vì sao target dùng `max_a' Q(s', a')`?**

**Trả lời:**

- Mục tiêu của Q-learning là học hàm giá trị **tối ưu** `Q*(s, a)` thoả phương trình Bellman tối ưu:

  ```
  Q*(s, a) = E[ r + γ · max_{a'} Q*(s', a') | s, a ]
  ```

- `max_{a'}` xuất hiện vì sau khi ở `s'`, agent được giả định sẽ hành động **tối ưu** (chọn action có
  Q lớn nhất). Nó mô tả giá trị của việc đạt tới `s'` khi theo policy tham lam.
- Nhờ dùng `max`, DQN học được policy tối ưu (off-policy) bất kể dữ liệu thu thập bằng ε-greedy
  (hành vi khám phá) hay policy cũ.
- Nếu thay bằng `Q(s', a')` với `a'` là action thực tế của hành vi → đó là SARSA (on-policy), học
  giá trị của policy đang hành xử chứ không phải policy tối ưu.
- Lưu ý: `max` gây **overestimation bias** (kỳ vọng của max ≥ max của kỳ vọng) — nền tảng của Double DQN.

## Câu 2
**Bootstrapping trong DQN là gì?**

**Trả lời:**

Bootstrapping là cập nhật giá trị của một trạng thái bằng cách **dùng chính ước lượng giá trị
hiện tại của trạng thái kế tiếp** thay vì chờ đến cuối episode mới biết tổng phần thưởng thật
(Monte Carlo):

```
y = r + γ max_a' Q_target(s', a')
```

- Ở DQN, target chứa `Q_target(s', a')` do mạng dự đoán, nên ta "tự dựa vào chính mình" để học.
- Ưu điểm: học online sau từng bước, không cần chờ episode kết thúc, giảm phương sai so với
  return Monte Carlo; phù hợp với episode dài hoặc không kết thúc.
- Nhược điểm: dễ lan truyền sai số và bất ổn, đặc biệt khi target thay đổi theo từng bước
  (đó là lý do cần target network).
- Ở bước kết thúc (`done = 1`), không có tương lai để bootstrap nên `y = r`.

## Câu 3
**Nếu target thay đổi liên tục thì điều gì xảy ra?**

**Trả lời:**

Nếu target được tính bằng chính mạng đang cập nhật (không có target network):

- Mỗi lần cập nhật `θ` làm **cả dự đoán `Q_θ(s, a)` lẫn target `r + γ max Q_θ(s', a')` thay đổi**.
  Bài toán hồi quy trở thành đuổi theo một mục tiêu luôn di chuyển (moving target).
- Có thể xảy ra vòng phản hồi dương: Q tăng → target tăng → Q tăng tiếp → **phân kỳ/giá trị nổ**.
- Đường loss dao động mạnh, không ổn định; policy có thể suy giảm đột ngột dù trước đó đang tốt
  (catastrophic forgetting / rơi khỏi vùng tốt).
- Trong RL, hiện tượng này đi kèm "deadly triad": bootstrapping + function approximation + off-policy.
- Giải pháp: target network (Phase 4) giữ target cố định trong một khoảng thời gian, hoặc
  Double DQN, soft update Polyak, giảm learning rate...

## Câu 4
**So sánh DQN với Q-learning dạng bảng (tabular).**

**Trả lời:**

| Tiêu chí | Q-learning bảng | DQN |
|---|---|---|
| Biểu diễn Q | Bảng `|S| × |A|`, cập nhật từng ô | Mạng `Q_θ(s,a)`, cập nhật trọng số `θ` |
| Không gian state | Hữu hạn, rời rạc, nhỏ | Liên tục, nhiều chiều (vector, ảnh) |
| Tổng quát hoá | Không (mỗi ô độc lập) | Có (state gần nhau chia sẻ tri thức) |
| Cập nhật | Trực tiếp `Q(s,a) ← Q + α[TD]` | Gradient descent (Adam) trên MSE loss |
| Dữ liệu | On-policy/off-policy đều được, mỗi transition dùng 1 lần | Thường kết hợp replay buffer để tái sử dụng dữ liệu |
| Ổn định | Có bảo đảm hội tụ (giả định đủ điều kiện) | Khó ổn định hơn, cần target network, replay, tuning |
| Siêu tham số | α, γ, ε | Kiến trúc mạng, lr, batch size, buffer, target update, ε decay... |
| Overestimation | Có nhưng thường nhẹ | Nghiêm trọng hơn do xấp xỉ hàm (→ Double DQN) |

Tóm lại, DQN là Q-learning mở rộng sang function approximation, đổi khả năng biểu diễn và tổng quát
hoá lấy yêu cầu ổn định hoá quá trình học.
