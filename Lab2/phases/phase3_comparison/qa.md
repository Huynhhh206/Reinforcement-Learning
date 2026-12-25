# Phase 3 — Câu hỏi cần trả lời (mục C, đề bài Lab 2)

Trả lời sau khi đã chạy thực nghiệm ở `algorithm.md` — dựa trên số liệu
thật (learning curve, bảng so sánh), không suy đoán trước khi có kết quả.

## Câu 1
Trình bày nguyên lý hoạt động của thuật toán Q-learning.
Vì sao Q-learning được gọi là phương pháp off-policy?

**Trả lời:** _(điền sau khi chạy Phase 1)_

## Câu 2
So sánh công thức cập nhật Q-value của Q-learning và SARSA.
Sự khác biệt này ảnh hưởng như thế nào đến chiến lược học của agent?

**Trả lời:** _(điền sau khi có cả 2 learning curve ở Phase 3)_

## Câu 3
Giải thích vai trò của chính sách ε-greedy trong hai thuật toán.
Điều gì xảy ra nếu:
- ε quá lớn?
- ε quá nhỏ?

**Trả lời:** _(điền sau khi quét epsilon_decay ở Bước 4, algorithm.md)_

## Câu 4
Trong môi trường có tính rủi ro cao (ví dụ nhiều trạng thái "nguy hiểm" dễ
làm mất thưởng), thuật toán Q-learning hay SARSA sẽ học an toàn hơn? Vì sao?

**Trả lời:** _(điền sau khi so sánh is_slippery=True ở Bước 3, algorithm.md)_

## Câu 5
Sau khi huấn luyện, nếu đồ thị tổng reward theo episode:
- Dao động mạnh
- Không tăng theo thời gian

Hãy nêu ba nguyên nhân có thể và cách khắc phục.

**Trả lời:** _(điền sau khi quan sát learning curve thật, đối chiếu với các
lần quét tham số ở Bước 4)_
