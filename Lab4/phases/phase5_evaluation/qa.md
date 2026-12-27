# Câu hỏi ôn tập Phase 5: Đánh giá và ablation

## Câu 1
**Khi nào model học tốt khi nhìn vào loss?**

**Trả lời:**

- Loss (MSE giữa `Q(s, a)` và target `y`) giảm dần và ổn định ở mức thấp cho thấy mạng đang khớp
  tốt các target TD hiện tại: quá trình tối ưu hồi quy hoạt động.
- Dấu hiệu học tốt qua loss: đường loss giảm và dao động nhỏ; không có dấu hiệu nổ (NaN/inf) hay
  tăng vọt kéo dài.
- **Nhưng loss thấp KHÔNG đồng nghĩa policy tốt.** Vì target phụ thuộc chính Q-network:
  - Nếu Q bị overestimate, mạng có thể khớp target sai với loss nhỏ.
  - Với replay/target, loss được đo trên các batch cũ/đa dạng; mức loss tuyệt đối thay đổi theo
    scale phần thưởng và môi trường.
  - Trong off-policy, dữ liệu hành vi khác policy hiện tại; loss thấp trên batch không đảm bảo
    cải thiện reward thực tế.
- Cần xem thêm **episode reward** (đặc biệt eval với ε = 0): policy tốt khi reward tăng/ổn định ở
  mức cao. Nếu loss giảm mà reward không tăng → nghi ngờ overestimation, bug target/loss, hoặc
  loss đang được tính sai.

## Câu 2
**Khi nào agent đạt policy tốt khi nhìn vào reward?**

**Trả lời:**

- Khi **episode reward trong đánh giá greedy (ε = 0)** tăng dần trong train và ổn định ở mức cao,
  đặc biệt trung bình `last_n` episode cuối đạt gần ngưỡng tối đa của môi trường.
- Với `CartPole-v1`, reward tối đa mỗi episode là 500; giải được khi trung bình 100 episode liên
  tiếp ≥ 475. Đường learning curve (kèm trung bình trượt 20) nên đi lên và bám sát vùng cao.
- Đánh giá phải tách biệt: chạy nhiều episode với seed khác, `ε = 0`, không cập nhật mạng; kết quả
  nhất quán qua nhiều seed (std nhỏ) và ít episode bị sụp reward.
- Ngoài reward, cần quan sát độ ổn định: không có hiện tượng policy tốt rồi suy giảm đột ngột
  (do vòng phản hồi target/overestimation), và không chỉ tốt "may mắn" ở một vài episode.
- Với bài toán khó hơn (reward thưa, ngưỡng thành công riêng), dùng chỉ số phù hợp (tỉ lệ thành công,
  số bước, return chiết khấu) thay vì chỉ reward thô.

## Câu 3
**Vì sao Deep RL khó ổn định hơn tabular RL?**

**Trả lời:**

- **Deadly triad:** kết hợp bootstrapping (target dùng Q ước lượng) + off-policy + function
  approximation (mạng phi tuyến) có thể gây phân kỳ; tabular Q-learning có bảo đảm hội tụ tốt hơn.
- **Moving target:** target thay đổi theo trọng số, tạo vòng phản hồi dương nếu không có target network.
- **Tương quan & non-i.i.d. dữ liệu:** các transition trong một trajectory tương quan; phân phối
  state thay đổi khi policy thay đổi (non-stationary), cần replay buffer để ổn định.
- **Overestimation bias:** `max` trên Q xấp xỉ bởi mạng gây chệch dương, lan truyền qua bootstrapping
  (Double DQN chỉ giảm bớt).
- **Tổng quát hoá có hai mặt:** cùng một cập nhật ở state `s` ảnh hưởng mọi state; nếu đặc trưng/mạng
  kém hoặc lr lớn, thay đổi cục bộ có thể phá giá trị đã học (catastrophic forgetting).
- **Nhạy siêu tham số:** lr, kích thước mạng, batch, ε decay, buffer, tần suất target update...
  thay đổi nhỏ có thể dẫn tới kết quả rất khác; khó tái lập nếu không quản lý seed.
- **Hiệu quả mẫu thấp & chi phí cao:** hàng trăm nghìn bước môi trường, thời gian tính toán lớn;
  đánh giá cần nhiều seed nên mỗi kết luận tốn kém hơn.
- Vì vậy quy trình đánh giá chuẩn (nhiều seed, ablation một yếu tố, tách eval) là bắt buộc để kết luận
  có cơ sở.

## Câu 4
**Overestimation bias là gì?**

**Trả lời:**

- Overestimation bias là xu hướng Q-learning/DQN **ước lượng quá cao** giá trị kỳ vọng của action tốt
  nhất, chủ yếu do toán tử `max`:

  ```
  E[ max_a Q(s, a) ] ≥ max_a E[ Q(s, a) ]
  ```

  (bất đẳng thức Jensen do `max` lồi). Ngay cả khi `Q(s,·)` là ước lượng không chệch cho từng action,
  lấy max của các ước lượng nhiễu vẫn cho kỳ vọng cao hơn giá trị max thật — nhiễu càng lớn, chệch càng nhiều.
- Trong DQN, sai số này còn lan truyền qua bootstrapping: target dùng `max Q_target(s', ·)` đã bị
  chệch dương → Q(s,a) học theo target cao → tiếp tục nuôi `max` ở bước trước → Q tăng ảo, policy
  có thể chọn action kém nhưng được ước lượng quá tốt, hoặc quá trình học phân kỳ.
- Hậu quả: learning curve bất ổn, reward có thể sụp dù loss nhìn "ổn định" trên target sai.
- **Giảm thiểu:**
  - Target network (Phase 4) giảm tương quan giữa target và mạng đang cập nhật, nhưng không loại bỏ
    hoàn toàn bias của `max`.
  - **Double DQN**: dùng mạng online chọn action, mạng target đánh giá:
    `y = r + γ · Q_{θ⁻}(s', argmax_{a'} Q_θ(s', a'))` — tách selection và evaluation, giảm chệch đáng kể.
  - Double DQN + Dueling, hoặc các phương pháp khác (clipping, Huber loss, giảm lr...).
