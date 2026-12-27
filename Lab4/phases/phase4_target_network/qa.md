# Câu hỏi ôn tập Phase 4: Target Network

## Câu 1
**Vì sao target network giúp ổn định?**

**Trả lời:**

- Không có target network, target `y = r + γ max Q_θ(s', a')` được tính bằng chính mạng đang cập
  nhật. Mỗi bước gradient làm `θ` đổi → `Q_θ(s', a')` đổi → target `y` đổi ngay → mạng lại đuổi
  theo mục tiêu mới. Đây là vòng phản hồi dương có thể làm Q-value tăng không kiểm soát hoặc
  dao động/phân kỳ.
- Target network giữ một bản sao `θ⁻` **đóng băng** trong khoảng giữa hai lần đồng bộ. Trong
  khoảng đó, bài toán là hồi quy về một target gần như cố định → gradient nhất quán, loss giảm
  mượt hơn.
- Việc cập nhật ít thường xuyên (`C = 200` bước) làm giảm tốc độ thay đổi của mục tiêu, giảm nguy cơ
  bùng nổ sai số do bootstrapping nhiều lần liên tiếp, tăng tính ổn định của quá trình học.
- Ngoài ra `torch.no_grad()` + `.eval()` đảm bảo target không bị cập nhật ngoài ý muốn.

## Câu 2
**Nếu không dùng target network thì sao?**

**Trả lời:**

- Target thay đổi mỗi bước cùng với `q_network` → hiện tượng moving target, loss dao động mạnh.
- Nguy cơ **overestimation lan truyền và phóng đại**: `Q(s', a')` được tối đa hoá, rồi giá trị đó
  lại trở thành target cho bước trước, tạo vòng lặp làm Q-value tăng giả tạo (divergence).
- Huấn luyện nhạy cảm với learning rate hơn; policy có thể đột ngột suy giảm, kết quả phụ thuộc
  may mắn/seed nhiều hơn.
- Trong thực hành, đôi khi môi trường đơn giản (CartPole) vẫn có thể học được nếu lr nhỏ và may mắn,
  nhưng chất lượng và độ ổn định kém hơn rõ rệt — đây là biến thể `--no-target-network` dùng để
  quan sát trong ablation Phase 5.
- Lưu ý: tắt target network **không** đồng nghĩa với on-policy; DQN vẫn bootstrapping với `max`,
  chỉ là target không được ổn định hoá.

## Câu 3
**Update quá thường xuyên thì ảnh hưởng gì?**

**Trả lời:**

- Nếu đồng bộ mỗi bước (`C = 1`, tương đương luôn copy `q_network` sang target):
  target thay đổi gần như liên tục như không có target network → mất lợi ích ổn định, dao động
  và overestimation tăng.
- Ở phía ngược lại, update **quá hiếm** (`C` rất lớn) cũng có hại: target bị lạc hậu (stale),
  phản ánh policy cũ; mạng học chậm, có thể tối ưu theo thông tin lỗi thời trong thời gian dài.
- Tần suất hợp lý phụ thuộc môi trường: thường từ vài trăm đến vài nghìn bước môi trường
  (mặc định 200 trong lab). Có thể dùng soft update (Polyak, `τ ≈ 0.005`) để target trượt mượt
  mỗi bước thay vì nhảy bậc, giảm độ nhạy với chu kỳ `C`.
- Tóm lại: cần cân bằng giữa **tính ổn định** (không đổi quá nhanh) và **tính cập nhật**
  (không lạc hậu quá lâu).
