# Câu hỏi ôn tập Phase 1: Q-network

## Câu 1
**Vì sao Q-table không dùng được cho state liên tục?**

**Trả lời:**

- Q-table lưu một ô nhớ cho **từng cặp `(s, a)` rời rạc**. Với state liên tục, tập trạng thái là
  vô hạn (uncountable) nên không thể liệt kê bảng.
- Nếu rời rạc hoá (discretize) state `d` chiều thành `k` mức mỗi chiều thì số trạng thái là `k^d`:
  bùng nổ tổ hợp (curse of dimensionality). Ví dụ `d = 8`, `k = 10` đã là `10^8` ô cho mỗi action.
  Rời rạc hoá thô còn gây mất thông tin (hai state rất khác nhau bị gộp chung ô), rời rạc hoá mịn
  thì quá nhiều ô và agent hiếm khi gặp lại cùng ô.
- Q-table không **tổng quát hoá**: kinh nghiệm ở một ô không lan sang state lân cận, mỗi ô phải
  được học riêng.
- Với Q-network, state liên tục là input của mạng; thông tin được chia sẻ qua trọng số chung nhờ
  tính liên tục và phi tuyến của mạng.

## Câu 2
**Function approximation trong RL là gì?**

**Trả lời:**

Function approximation là dùng một hàm có tham số `f_θ` (ở đây là mạng nơ-ron với trọng số `θ`)
để xấp xỉ một hàm giá trị thay vì lưu bảng:

```
Q_θ(s, a) ≈ Q*(s, a)
```

Thay vì học từng giá trị riêng lẻ, ta tối ưu `θ` để `Q_θ` khớp với target nhận được từ trải nghiệm
(Bellman backup). Lợi ích:

- xử lý được state liên tục/kích thước lớn (ảnh, vector);
- tổng quát hoá: cập nhật ở state `s` ảnh hưởng tích cực tới các state gần `s`;
- số tham số tăng theo kích thước mạng chứ không theo kích thước không gian trạng thái;
- có thể học biểu diễn đặc trưng tốt thay cho việc thiết kế đặc trưng thủ công.

Cái giá là mất đảm bảo hội tụ như bảng (deadly triad khi kết hợp bootstrapping + off-policy + phi tuyến).

## Câu 3
**Vì sao output layer có số node bằng số action?**

**Trả lời:**

- Mỗi node ở lớp cuối tương ứng với một action `a_i`, giá trị của nó là `Q_θ(s, a_i)`.
- Với cùng một input state, một lần forward cho ngay vector Q của **tất cả** action:
  chọn action chỉ cần `argmax`, tính target `max_a' Q(s', a')` cũng chỉ cần một lần forward
  → nhanh hơn nhiều so với kiến trúc nhận `(s, a)` và phải chạy `|A|` lần.
- Số action rời rạc, hữu hạn nên số node output cố định.
- Lưu ý: chỉ áp dụng cho không gian action rời rạc. Với action liên tục (như `BipedalWalker-v3`),
  cần phương pháp khác (ví dụ discretize action hoặc thuật toán actor-critic liên tục như DDPG/PPO).

## Câu 4
**Vai trò của ReLU là gì?**

**Trả lời:**

- ReLU `f(x) = max(0, x)` đưa **tính phi tuyến** vào mạng; nhờ đó mạng xấp xỉ được các hàm
  phi tuyến phức tạp như `Q*(s, a)` của CartPole/LunarLander.
- Nếu chỉ có các lớp `Linear` nối tiếp, toàn bộ mạng tương đương một phép biến đổi tuyến tính,
  không thể biểu diễn quan hệ phi tuyến giữa state (góc sào, vận tốc...) và giá trị action.
- ReLU rẻ tính toán, gradient đơn giản (1 nếu `x > 0`, 0 nếu `x < 0`) và ít bão hoà so với
  sigmoid/tanh, giúp lan truyền gradient tốt qua nhiều lớp.
- Nhược điểm: có thể gây "neuron chết" nếu đầu vào luôn âm; có thể thay bằng LeakyReLU/ELU.
- Lớp cuối **không** dùng ReLU vì Q-value có thể âm và cần miền giá trị tự do.

## Câu 5
**Neural network giúp generalize như thế nào?**

**Trả lời:**

- Mạng là hàm liên tục theo trọng số `θ` và là hàm phi tuyến theo input `s`: các state gần nhau
  được ánh xạ tới các đặc trưng gần nhau ở các lớp ẩn và thường cho Q-value gần nhau.
- Trọng số được cập nhật dựa trên nhiều state trong batch (ở DQN: sample từ replay buffer).
  Một cập nhật từ state `s` làm thay đổi `Q_θ` trên một vùng quanh `s`, nên kinh nghiệm được
  chia sẻ và lan truyền sang vùng chưa từng "thăm" chính xác.
- Nhờ biểu diễn đặc trưng học được (representation learning), mạng có thể tự tổng hợp các đặc trưng
  như góc sào, vận tốc góc từ vector state thô, cho phép suy luận hành vi tương tự ở các trạng thái lân cận.
- Hệ quả là cần ít dữ liệu hơn Q-table cho không gian lớn, đổi lại phụ thuộc vào kiến trúc,
  siêu tham số và tính ổn định của quá trình huấn luyện.
