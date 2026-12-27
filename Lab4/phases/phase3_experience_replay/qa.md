# Câu hỏi ôn tập Phase 3: Experience Replay

## Câu 1
**Vì sao không train trực tiếp từng bước?**

**Trả lời:**

Khi train ngay trên từng transition vừa thu được (online, không replay):

- Các mẫu liên tiếp **tương quan mạnh** (state sau chỉ khác state trước một chút) → vi phạm giả
  định i.i.d. của SGD; gradient bị lệch theo một vùng nhỏ, mạng dễ "học thuộc" đoạn hiện tại.
- Mỗi transition chỉ dùng **một lần** rồi bỏ → hiệu quả mẫu thấp.
- Kết hợp với target tự cập nhật (moving target), quá trình học dễ dao động, phân kỳ hoặc quên
  kiến thức cũ (catastrophic forgetting).
- Dữ liệu thu thập từ policy đang thay đổi liên tục, phân phối không ổn định.

Replay buffer giải quyết bằng cách lưu dữ liệu lại, trộn lẫn nhiều thời điểm/episode và lấy mẫu
ngẫu nhiên theo batch → giảm phương sai gradient, tái sử dụng dữ liệu, ổn định hơn.

## Câu 2
**Correlation trong RL là gì?**

**Trả lời:**

Correlation (tương quan) trong RL là việc các mẫu huấn luyện **không độc lập với nhau**, chủ yếu
vì chúng đến từ các bước liên tiếp trong cùng một trajectory:

- `s_{t+1}` được sinh ra từ `s_t` và `a_t`, nên hai trạng thái/thẻ chuyển liền kề gần như cùng phân
  phối; ví dụ trong CartPole, vị trí và góc sào thay đổi rất ít giữa hai bước liên tiếp.
- Toàn bộ episode là một chuỗi Markov có tương quan chuỗi; mẫu đầu và cuối episode không giống nhau.
- Ngoài ra dữ liệu phụ thuộc **policy hiện tại**: khi mạng đổi, phân phối state thăm đổi theo (non-stationary).

Với SGD, batch lý tưởng gồm các mẫu độc lập cùng phân phối. Tương quan làm gradient có độ lệch cao
và dao động, dễ rơi vào vùng tối ưu cục bộ của một đoạn ngắn. Replay buffer trộn mẫu từ nhiều thời
điểm khác nhau, phá tương quan chuỗi và làm batch gần i.i.d. hơn.

## Câu 3
**Replay buffer giúp gì cho convergence?**

**Trả lời:**

- **Giảm tương quan:** lấy ngẫu nhiên từ nhiều episode/thời điểm → batch đa dạng, đại diện cho phân
  phối rộng hơn, gradient ít lệch → hàm Q hội tụ ổn định hơn.
- **Tái sử dụng dữ liệu:** mỗi transition được sample nhiều lần → hiệu quả mẫu tăng, đặc biệt quan
  trọng với môi trường mô phỏng đắt hoặc robot thật.
- **Làm mượt phân phối mẫu:** buffer giữ lại dữ liệu cũ trong một khoảng thời gian, giảm sốc phân
  phối khi policy đổi đột ngột.
- **Phù hợp off-policy:** vì Q-learning/DQN dùng target `max`, dữ liệu từ policy cũ vẫn hữu ích,
  nên có thể xem lại nhiều lần mà không sai lệch khái niệm.
- Lưu ý: replay không đảm bảo hội tụ tuyệt đối (vẫn cần target network, learning rate hợp lý);
  buffer quá lớn có thể chứa dữ liệu lỗi thời, và sampling hoàn toàn ngẫu nhiên không tập trung vào
  mẫu có TD error cao (giải quyết bằng Prioritized Experience Replay).

## Câu 4
**Buffer size ảnh hưởng thế nào?**

**Trả lời:**

- **Quá nhỏ:** buffer nhanh đầy và ghi đè liên tục, các transition trong buffer chỉ đến từ vài
  chục/hàng trăm bước gần nhất → vẫn tương quan theo thời gian, mất đa dạng; agent dễ quên những
  tình huống hiếm (ví dụ trạng thái gần đổ sào); kết quả huấn luyện dao động mạnh.
- **Quá lớn:** tốn bộ nhớ (với state ảnh càng rõ); chứa nhiều dữ liệu cũ từ policy yếu, phân phối
  khác policy hiện tại (off-policy drift) → học chậm, thậm chí kém hơn; mỗi batch có xác suất thấp
  chứa các mẫu mới quan trọng; thời gian khởi động (lấp đầy) lâu nếu cần sample đa dạng.
- **Lựa chọn hợp lý:** cỡ vài nghìn đến vài chục nghìn cho môi trường state thấp chiều như CartPole
  (mặc định `10 000`), lớn hơn cho môi trường phức tạp nếu đủ RAM; có thể chỉnh bằng thực nghiệm
  (ablation).
- Trong lab, `BUFFER_SIZE = 10000` là mặc định; khi tắt replay ta thấy rõ tác động của việc thiếu
  bộ nhớ đa dạng ở Phase 5.
