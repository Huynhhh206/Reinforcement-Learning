# Câu hỏi ôn tập Phase 3: Q-function Approximation

## Câu 1
Vì sao Q-table không phù hợp với state liên tục?

**Trả lời:**
- Q-table cần một ô nhớ cho từng cặp `(s, a)` rời rạc; state liên tục (như CartPole 4 chiều)
  có vô hạn giá trị nên không thể liệt kê bảng.
- Nếu rời rạc hoá `d` chiều thành `k` mức mỗi chiều thì số trạng thái là `k^d` — bùng nổ tổ hợp
  (curse of dimensionality); rời rạc thô gây mất thông tin, mịn thì bảng quá thưa và hiếm khi gặp
  lại cùng ô.
- Q-table cũng không tổng quát hoá: kinh nghiệm ở một ô không lan sang state lân cận.

## Câu 2
Ý tưởng của function approximation là gì?

**Trả lời:**
- Dùng một hàm có tham số `f_θ` (ở đây là mạng nơ-ron với trọng số `θ`) để xấp xỉ hàm giá trị
  thay vì lưu bảng: `Q_θ(s, a) ≈ Q*(s, a)`.
- Tối ưu `θ` để `Q_θ` khớp với target từ trải nghiệm (TD/Bellman backup).
- Lợi ích: nhận state liên tục trực tiếp, tổng quát hoá giữa các state gần nhau, số tham số tăng
  theo kích thước mạng thay vì không gian trạng thái.

## Câu 3
Sự khác biệt giữa Q-table và Q-network.

**Trả lời:**
- **Q-table:** lưu giá trị riêng cho từng `(s, a)`; cập nhật chỉ ô được ghé thăm; chính xác trên
  state rời rạc nhỏ, hội tụ có đảm bảo hơn; không tổng quát hoá, không dùng được cho state liên
  tục/lớn.
- **Q-network:** xấp xỉ hàm bằng mạng với trọng số chung `θ`; nhận state liên tục; tổng quát hoá
  và học được đặc trưng; nhưng cập nhật ảnh hưởng tới mọi state (có thể quên), kém ổn định hơn và
  cần điều chỉnh learning rate/kiến trúc.
- Về tốc độ: Q-network học chậm hơn trên bảng nhỏ nhưng mở rộng tốt cho bài toán lớn; Q-table
  nhanh và đơn giản nhưng không mở rộng.

## Câu 4
Giải thích kiến trúc mạng neural dùng để xấp xỉ Q(s, a).

**Trả lời:**
- Input: state vector 4 chiều của CartPole `(B, 4)`.
- Các lớp ẩn: `Linear(4 → 64) + ReLU`, `Linear(64 → 64) + ReLU`.
- Output: `Linear(64 → 2)` (2 hành động của CartPole), không activation ở lớp cuối.
- Output `(B, 2)` là Q-value cho mọi action từ một lần forward; chọn action bằng `argmax`, tính
  target bằng `max`.
- Trọng số được khởi tạo ngẫu nhiên (PyTorch mặc định) và cập nhật bằng Adam + MSE loss.

## Câu 5
Vì sao output layer có số node bằng số action?

**Trả lời:**
- Mỗi node đại diện cho Q-value của một hành động: `Q_θ(s, a_1), ..., Q_θ(s, a_|A|)`.
- Nhờ vậy một lần forward cho toàn bộ Q(s, ·); chọn action chỉ cần `argmax`, tính target
  `max_a' Q(s',a')` cũng chỉ một lần forward — hiệu quả hơn chạy mạng |A| lần.
- Với CartPole có 2 hành động nên output layer có 2 node.

## Câu 6
Vai trò của hàm ReLU trong mạng.

**Trả lời:**
- ReLU (`f(x) = max(0, x)`) đưa tính phi tuyến vào mạng; nhờ nhiều lớp phi tuyến, mạng có thể xấp
  xỉ hàm Q phức tạp.
- Nếu chỉ dùng các lớp Linear nối tiếp, cả mạng tương đương một ánh xạ tuyến tính, không đủ khả
  năng biểu diễn quan hệ phức tạp giữa state và Q-value.
- ReLU rẻ tính toán, ít gây bão hoà ở vùng dương so với sigmoid/tanh và hỗ trợ lan gradient tốt
  (có thể có "dead ReLU" nhưng ít gặp với mạng nhỏ như CartPole).

## Câu 7
Giải thích hàm loss trong Q-learning với neural network.

**Trả lời:**
- Loss MSE giữa Q dự đoán cho action đã chọn và TD target:
  `L(θ) = (r + γ max_a' Q_θ(s',a') − Q_θ(s,a))²`.
- Target được tính với `torch.no_grad()` (coi như hằng số) để chỉ Q(s,a) nhận gradient; tránh
  cập nhật làm target chạy theo một cách không ổn định.
- Tối ưu bằng Adam (`lr = 1e-3`); loss càng nhỏ nghĩa là `Q_θ(s,a)` càng khớp target hiện tại
  (nhưng chưa chắc chính sách tốt vì target phụ thuộc chính mạng).

## Câu 8
Vì sao target có dạng max Q(s', a)?

**Trả lời:**
- Theo phương trình tối ưu Bellman cho Q-learning, giá trị của `(s,a)` là reward tức thời cộng
  reward chiết khấu tốt nhất có thể từ `s'`:
  `Q*(s,a) = r + γ max_a' Q*(s',a')`.
- Dùng `max` là đặc trưng off-policy: target giả định chọn hành động tốt nhất ở `s'` thay vì hành
  động thực tế của ε-greedy, nên agent học chính sách tham lam tối ưu.
- Nếu `s'` kết thúc (`done`), target chỉ là `r`, không cộng `γ max Q`.

## Câu 9
Điều gì xảy ra nếu target thay đổi quá nhanh? So sánh Q-network với Q-table về: khả năng tổng
quát hóa, tốc độ học.

**Trả lời:**
- Nếu target thay đổi quá nhanh (cùng mạng vừa tạo target vừa bị cập nhật, không có target network
  hay replay): quá trình học giống đuổi theo "mục tiêu di động", dễ dao động/phân kỳ, quên kinh
  nghiệm cũ, reward khó tăng ổn định.
- **Tổng quát hoá:** Q-network tổng quát hoá tốt (state gần nhau chia sẻ trọng số); Q-table không
  tổng quát hoá, mỗi ô học riêng.
- **Tốc độ học:** trên bài toán nhỏ rời rạc như FrozenLake, Q-table hội tụ nhanh và ổn định hơn;
  Q-network cần nhiều gradient step hơn, nhạy learning rate/kiến trúc nhưng mở rộng được cho
  state liên tục/lớn nơi Q-table bất khả thi.

## Câu 10
Quan sát đồ thị loss: khi nào model học tốt?

**Trả lời:**
- Loss có xu hướng giảm dần và ổn định ở vùng thấp theo episode/steps, không nổ (NaN/Inf) hoặc
  dao động cực lớn.
- Cần hiểu loss giảm chỉ là mạng khớp target hiện tại; vì target phụ thuộc chính mạng và target
  di động, một loss thấp đơn thuần chưa chứng minh chính sách tốt — phải xem kèm reward.
- Nếu loss giảm nhưng reward không tăng: có thể mạng chỉ khớp giá trị tầm thường hoặc chưa đủ
  episode/khám phá.

## Câu 11
Quan sát reward: khi nào agent đạt policy tốt?

**Trả lời:**
- Reward trung bình (đặc biệt 50–100 episode cuối) tăng cao và ổn định, tiến gần mức tối đa của
  CartPole (reward `+1` mỗi bước, tối đa 500 bước/episode → khoảng 500).
- Đường trung bình trượt có xu hướng đi lên rõ rệt, dao động nhỏ dần; khi đánh giá với `ε = 0`
  agent giữ sào được lâu.
- Trong script 300 episode, reward có thể chưa đạt tối đa; cần đánh giá theo xu hướng tăng và so
  sánh giữa các cấu hình (episode, lr, seed) thay vì chỉ một episode.
