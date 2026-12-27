# Phase 3 — Câu hỏi cần trả lời (mục C, đề bài Lab 2)

Các câu trả lời dưới đây là hướng giải thích mẫu. Khi làm báo cáo, cần bổ sung số liệu thực tế
(reward trung bình, tỉ lệ thắng, độ lệch chuẩn, biểu đồ) từ `results/phase3_comparison/`.

## Câu 1
Trình bày nguyên lý hoạt động của thuật toán Q-learning.
Vì sao Q-learning được gọi là phương pháp off-policy?

**Trả lời:**
- Q-learning duy trì Q-table `|S| × |A|`, khởi tạo 0. Mỗi episode, agent chọn hành động theo
  ε-greedy, thực hiện bước môi trường nhận `(r, s')`, rồi cập nhật:
  `Q(s,a) ← Q(s,a) + α · [r + γ · max_a' Q(s',a') − Q(s,a)]`.
  Sau mỗi episode giảm `ε`.
- Q-learning là **off-policy** vì target dùng `max_a' Q(s',a')` — giá trị của hành động tốt nhất
  giả định ở `s'` — chứ không phải giá trị của hành động thực tế mà agent sẽ chọn theo chính sách
  ε-greedy. Nói cách khác, chính sách hành vi (behavior policy) tách rời chính sách đích (target
  policy), nên agent có thể học chính sách tối ưu trong khi vẫn đang khám phá.

## Câu 2
So sánh công thức cập nhật Q-value của Q-learning và SARSA.
Sự khác biệt này ảnh hưởng như thế nào đến chiến lược học của agent?

**Trả lời:**
- Q-learning: `Q(s,a) ← Q(s,a) + α · [r + γ · max_a' Q(s',a') − Q(s,a)]`.
- SARSA: `Q(s,a) ← Q(s,a) + α · [r + γ · Q(s',a') − Q(s,a)]`, với `a'` được chọn theo ε-greedy
  ngay sau khi quan sát `s'` và trước khi cập nhật.
- Q-learning luôn đánh giá theo hành động tốt nhất giả định → học hướng tới chính sách tham lam
  tối ưu, có thể chọn đường đi tối ưu nhưng sát nguy hiểm hơn.
- SARSA đánh giá theo đúng hành động agent thực sự sẽ đi tiếp, kể cả khi hành động đó là ngẫu
  nhiên do `ε` → ước lượng giá trị của chính sách ε-greedy đang chạy, thường thận trọng hơn ở
  vùng gần hố (đặc biệt khi `is_slippery=True`). Trên FrozenLake chênh lệch có thể nhỏ, cần dựa
  vào bảng số liệu nhiều seed để kết luận.

## Câu 3
Giải thích vai trò của chính sách ε-greedy trong hai thuật toán.
Điều gì xảy ra nếu:
- ε quá lớn?
- ε quá nhỏ?

**Trả lời:**
- ε-greedy cân bằng khám phá (exploration) và khai thác (exploitation): với xác suất `ε` chọn
  hành động ngẫu nhiên, với xác suất `1−ε` chọn hành động có Q lớn nhất. Trong cả hai thuật toán,
  ε-greedy là chính sách hành vi; khác biệt là SARSA dùng luôn hành động được chọn bởi chính sách
  này để tính target, còn Q-learning dùng `max` (bỏ qua phần ngẫu nhiên).
- `ε` quá lớn (hoặc giảm quá chậm): agent khám phá quá nhiều, hành vi gần như ngẫu nhiên, hội tụ
  chậm, learning curve dao động và không tận dụng được Q-table đã học.
- `ε` quá nhỏ (hoặc giảm quá nhanh): agent khai thác sớm các giá trị chưa đủ tốt, dễ kẹt ở đường đi
  cục bộ; ở SARSA, `ε` nhỏ cũng làm mất tính thận trọng đặc trưng. Với `epsilon_decay` 0.99 thường
  hội tụ nhanh nhưng dễ kém ổn định; 0.9999 khám phá lâu, hội tụ chậm nhưng có thể tránh kẹt tốt
  hơn. Cần đối chiếu bảng quét decay thực tế.

## Câu 4
Trong môi trường có tính rủi ro cao (ví dụ nhiều trạng thái "nguy hiểm" dễ
làm mất thưởng), thuật toán Q-learning hay SARSA sẽ học an toàn hơn? Vì sao?

**Trả lời:**
- **SARSA** thường học chính sách an toàn hơn trong môi trường rủi ro.
- Lý do: SARSA tính target bằng `Q(s', a')` với `a'` được chọn theo ε-greedy, nên nó tính cả khả
  năng hành động khám phá ngẫu nhiên dẫn tới trạng thái nguy hiểm. Những đường đi sát hố bị trừ
  giá trị vì "bị phạt" khi `a'` ngẫu nhiên rơi xuống hố.
- Q-learning dùng `max Q(s', ·)`, luôn giả định sẽ chọn hành động tốt nhất ở `s'`, không tính rủi
  ro khám phá; nó có thể chọn đường đi tối ưu sát mép nguy hiểm hơn. Trên FrozenLake
  `is_slippery=True`, cần xem số liệu độ ổn định/tỉ lệ thắng nhiều seed để kiểm chứng xu hướng này
  (khác biệt trên lưới 4x4 có thể nhỏ).

## Câu 5
Sau khi huấn luyện, nếu đồ thị tổng reward theo episode:
- Dao động mạnh
- Không tăng theo thời gian

Hãy nêu ba nguyên nhân có thể và cách khắc phục.

**Trả lời:**
- **Dao động mạnh:**
  1. `α` quá lớn → cập nhật Q nhảy mạnh; khắc phục: giảm `α` (ví dụ 0.05–0.1) hoặc dùng learning
     rate giảm dần.
  2. `ε` còn lớn/giảm quá chậm hoặc môi trường `is_slippery=True` có ngẫu nhiên cao; khắc phục:
     giảm `epsilon_decay` phù hợp, tăng số episode, đánh giá bằng trung bình trượt thay vì từng
     episode, lặp nhiều seed và lấy trung bình.
  3. Q-table chưa đủ mẫu cho một số trạng thái (reward thưa, ít tới đích); khắc phục: tăng số
     episode, tăng `ε` ban đầu hoặc giảm tốc độ giảm `ε`, kiểm tra tie-breaking/chính sách thăm dò.
- **Không tăng theo thời gian:**
  1. `ε` giảm quá nhanh hoặc chính sách kẹt ở cực tiểu cục bộ (ví dụ argmax luôn chọn một hướng);
     khắc phục: tăng `epsilon_decay` (0.999–0.9999), phá đồng điểm ngẫu nhiên khi Q bằng nhau.
  2. `γ` quá nhỏ làm agent không lan truyền được reward ở cuối episode về đầu; khắc phục: tăng `γ`
     gần 1 (0.99).
  3. Lỗi cài đặt: cập nhật sai target (ví dụ dùng `Q` hiện tại nhưng quên bootstrap/không xử lý
     trạng thái kết thúc), không chọn đủ hành động, hoặc đánh giá sai; khắc phục: kiểm tra công
     thức, viết test, so sánh với `is_slippery=False` để debug.
- Cách khắc phục chung: quét tham số có kiểm soát (một biến mỗi lần), so sánh trên nhiều seed và
  đọc biểu đồ trung bình trượt.
