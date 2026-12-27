# Câu hỏi ôn tập Phase 4: So sánh tổng hợp

## Câu 1
Vì sao không so sánh trực tiếp reward của TD(0)/Monte Carlo với n-step Q-learning/Q-network?

**Trả lời:**
- TD(0) và Monte Carlo ở Phase 1 là **prediction** dưới một policy random cố định: chúng ước
  lượng `V(s)`, không cố gắng cải thiện chính sách và không có mục tiêu tối đa hoá reward.
- n-step Q-learning và Q-network là **control**: chúng chọn hành động theo ε-greedy/tham lam và
  học chính sách để giữ sào lâu (reward tăng). Vì mục tiêu khác nhau, so reward trực tiếp là so
  sai khác bản chất.
- Cách so đúng: Phase 1 so bằng sai số giá trị `|V_TD − V_MC|` (và/hoặc sai số so với tham chiếu);
  Phase 2–3 so bằng reward/độ ổn định của chính sách học được.

## Câu 2
Vì sao cần chạy nhiều seed khi so sánh các phương pháp?

**Trả lời:**
- Mỗi seed quyết định chuỗi random của môi trường (reset, hành động nếu random), khởi tạo trọng
  số mạng và thứ tự dữ liệu. Một seed có thể may mắn hoặc xui.
- CartPole mặc dù đơn giản nhưng Q-network có variance cao, n-step cũng nhạy với seed; kết luận
  từ 1 seed dễ sai lệch.
- Chạy nhiều seed (`SEEDS = (0, 1, 2)`), báo cáo trung bình ± độ lệch chuẩn và xem dải phân bố
  giúp kết luận đáng tin cậy hơn.

## Câu 3
Cách so sánh TD(0) với Monte Carlo trong Phase 4 như thế nào?

**Trả lời:**
- So sánh trên cùng policy random cố định, cùng trajectory/seed, trên lưới rời rạc hoá giống
  nhau.
- Chỉ số: sai số `|V_TD(s) − V_MC(s)|` trung bình trên các state đã ghé thăm theo episode; xem
  xu hướng giảm và mức ổn định ở 50 episode cuối.
- Đánh giá định tính: TD(0) online/bootstrap, bias cao–variance thấp, hội tụ nhanh hơn; MC
  offline/return thật, không bias–variance cao, ổn định kém hơn.

## Câu 4
Với kết quả n-step `n = 1, 3, 5`, nên chọn `n` nào và vì sao?

**Trả lời:**
- Không có lựa chọn cố định; dựa trên bảng reward TB ± std nhiều seed và learning curve:
  - `n = 1` ổn định nhất, ít variance nhưng lan reward chậm.
  - `n = 3` thường cân bằng giữa tốc độ học và độ ổn định.
  - `n = 5` có thể học nhanh hơn nhưng dao động mạnh hơn.
- Nếu ưu tiên độ ổn định chọn `n` nhỏ; nếu reward thưa/cần lan nhanh và episode ngắn có thể chọn
  `n` lớn hơn. Kết luận phải kèm số liệu thực tế từ `results/plots/nstep{n}_curve.png`.

## Câu 5
So sánh Q-table (state rời rạc hoá) với Q-network trong bài toán CartPole.

**Trả lời:**
- **Q-table (Phase 2):** dùng state rời rạc hoá `6^4 = 1296` bin; đơn giản, cập nhật ổn định, hội
  tụ nhanh trên bài toán nhỏ; nhưng mất thông tin do gộp bin và không tổng quát hoá; khó mở rộng
  cho state nhiều chiều hoặc liên tục mịn.
- **Q-network (Phase 3):** nhận trực tiếp state 4 chiều liên tục; tổng quát hoá tốt, chia sẻ
  trọng số, học được biểu diễn; nhưng huấn luyện kém ổn định (đặc biệt chưa có replay buffer và
  target network), nhạy learning rate/số episode và cần nhiều gradient step hơn.
- Về tốc độ học: Q-table nhanh hơn trên không gian nhỏ; Q-network chậm hơn nhưng là lựa chọn mở
  rộng cho không gian lớn.

## Câu 6
Vì sao Q-network trong Lab 3 kém ổn định hơn khi dùng replay buffer và target network ở Lab 4?

**Trả lời:**
- Lab 3 cập nhật trực tuyến từng transition: các mẫu liên tiếp tương quan mạnh, mạng dễ "quên"
  kinh nghiệm cũ và bị chi phối bởi trạng thái vừa gặp.
- Target `r + γ max Q_θ(s')` dùng chính mạng đang cập nhật → target thay đổi mỗi bước; mạng đuổi
  theo mục tiêu di động nên loss/reward dao động, dễ phân kỳ (deadly triad: bootstrapping +
  off-policy + function approximation).
- Replay buffer (Lab 4) trộn mẫu ngẫu nhiên, phá tương quan và dùng lại dữ liệu nhiều lần;
  target network giữ target cố định định kỳ → ổn định huấn luyện hơn.

## Câu 7
Nên trình bày kết quả tổng hợp trong báo cáo như thế nào?

**Trả lời:**
- Với mỗi phase: mô tả thí nghiệm (tham số, số seed), đưa biểu đồ và bảng số liệu trung bình ±
  độ lệch chuẩn, rồi nhận xét xu hướng.
- Bảng tổng hợp:
  - Prediction: TD(0) vs MC (tính chất online, bias, variance, sai số cuối).
  - Control: n-step `n = 1, 3, 5` và Q-network (reward TB, độ ổn định, tốc độ học, ưu/nhược).
- Kết luận liên hệ lý thuyết bias–variance, đặc điểm state liên tục và động cơ của Lab 4; ghi rõ
  hạn chế (số episode/seed nhỏ, kết quả phụ thuộc siêu tham số).

## Câu 8
Hạn chế của thí nghiệm tổng hợp trong Lab 3 là gì và cách cải thiện?

**Trả lời:**
- Hạn chế: quy mô nhỏ (500 episode, 3 seed), CartPole reward khá dày, Q-network 300 episode
  chưa chắc hội tụ, chưa có đánh giá greedy tách biệt cho mọi phương pháp, chưa kiểm định thống
  kê.
- Cải thiện: tăng số episode/seed, cố định cùng cấu hình khi so sánh, chạy đánh giá riêng với
  `ε = 0`, báo cáo trung bình ± std và khoảng tin cậy, thử thêm môi trường reward thưa (ví dụ
  FrozenLake hoặc Acrobot) và dùng replay buffer/target network cho Q-network.
