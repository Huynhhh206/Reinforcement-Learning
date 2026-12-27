# Phase 2 — SARSA: Câu hỏi ôn tập

## Câu 1
**SARSA là gì và tên gọi xuất phát từ đâu?**

**Trả lời:**
- SARSA là thuật toán TD control **on-policy** cập nhật giá trị hành động dựa trên bộ
  `(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})`.
- Công thức: `Q(s,a) ← Q(s,a) + α · [r + γ · Q(s',a') − Q(s,a)]`.
- Tên gọi là viết tắt của chuỗi State–Action–Reward–State–Action–NextAction.

## Câu 2
**Vì sao SARSA là on-policy? Nó khác Q-learning ở điểm cốt lõi nào?**

**Trả lời:**
- Trong SARSA, hành động `a'` dùng trong target được chọn bởi **cùng chính sách** (ε-greedy) đang
  dùng để tương tác với môi trường. Do đó chính sách hành vi và chính sách được đánh giá là một.
- Q-learning dùng `max_a' Q(s', a')` — hành động tốt nhất giả định, không phải hành động agent
  thực sự sẽ chọn — nên tách rời behavior policy và target policy (off-policy).
- Hệ quả: Q của SARSA phản ánh chất lượng chính sách ε-greedy hiện tại; Q-learning hướng tới
  chính sách tham lam tối ưu.

## Câu 3
**Vì sao phải chọn `a'` trước khi cập nhật Q và tái sử dụng `a'` ở bước kế tiếp?**

**Trả lời:**
- SARSA định nghĩa target bằng giá trị của hành động **thực sự sẽ thực hiện** ở bước tiếp theo.
  Nếu chọn `a'` sau khi cập nhật hoặc chọn lại mỗi vòng, hành động dùng trong target không còn
  nhất quán với hành động agent thực hiện.
- Tái sử dụng `a'` (`s ← s', a ← a'`) đảm bảo chuỗi `(s, a, r, s', a')` khép kín đúng một lần
  chọn hành động cho mỗi bước môi trường, tránh chọn hai lần gây sai lệch phân bố hành vi.
- Đây là lỗi cài đặt phổ biến nhất khiến SARSA vô tình trở thành dạng lai với Q-learning.

## Câu 4
**Xử lý trạng thái kết thúc trong SARSA như thế nào?**

**Trả lời:**
- Khi `terminated = True`, target phải là `r`, không cộng `γ · Q(s', a')` dù `a'` vẫn được chọn
  (hoặc có thể bỏ qua việc chọn `a'` khi đã kết thúc).
- Nếu vẫn bootstrap từ trạng thái kết thúc (Q bằng 0) thì trên FrozenLake giá trị cũng bằng 0,
  nhưng về nguyên tắc phải xử lý tường minh để đúng với mọi môi trường.
- Code CLI hiện tại dùng `done = terminated or truncated` và vẫn tính target `reward + gamma *
  Q[next_state, next_action]`; với FrozenLake trạng thái cuối có Q = 0 nên không gây sai khác
  đáng kể, nhưng module khung nên tách rõ `terminated` và `truncated`.

## Câu 5
**Vì sao SARSA thường được xem là "an toàn" hơn Q-learning?**

**Trả lời:**
- SARSA đưa cả phần khám phá ngẫu nhiên do `ε` vào target: nếu hành động ngẫu nhiên `a'` có thể
  dẫn tới hố, `Q(s', a')` thấp và giá trị đường đi gần nguy hiểm bị kéo xuống.
- Q-learning luôn dùng `max Q(s', ·)`, tức giả định agent sẽ chọn hành động tốt nhất ở `s'`, bỏ
  qua rủi ro trượt chân/khám phá; do đó nó có thể chọn đường đi tối ưu nhưng sát hố hơn.
- Trên FrozenLake, khác biệt này có thể nhỏ; cần thực nghiệm với `is_slippery=True` và nhiều seed
  để kiểm chứng thay vì kết luận máy móc.

## Câu 6
**Ảnh hưởng của ε-greedy và `epsilon_decay` tới SARSA?**

**Trả lời:**
- `ε` quyết định mức khám phá; `ε` lớn làm SARSA đánh giá thấp các hành động gần nguy hiểm (thận
  trọng hơn) nhưng hội tụ chậm hơn.
- `ε` giảm nhanh (`decay` nhỏ như 0.99): khai thác sớm, có thể kẹt ở chính sách chưa tốt vì chưa
  khám phá đủ; `decay` quá gần 1 (0.9999): khám phá lâu, learning curve tăng chậm, dao động lâu.
- Nên quét `epsilon_decay ∈ {0.99, 0.999, 0.9999}` như Phase 3 để chọn cân bằng giữa tốc độ hội
  tụ và chất lượng chính sách cuối.

## Câu 7
**Cách đánh giá chính sách SARSA sau huấn luyện?**

**Trả lời:**
- Dùng chính sách tham lam `a = argmax_a Q(s, a)` (`ε = 0`), không cập nhật Q-table.
- Chạy nhiều episode (ví dụ 100–1000) trên môi trường đánh giá, tính tỉ lệ thắng, reward trung
  bình, số bước trung bình.
- Để công bằng với Phase 1, dùng cùng tham số, cùng số episode đánh giá và cùng seed; lặp nhiều
  seed rồi báo cáo trung bình ± độ lệch chuẩn.

## Câu 8
**Làm sao kiểm tra Q-table học được là "đúng"?**

**Trả lời:**
- Với `is_slippery=False`, bản đồ 4x4 có đường đi tối ưu cố định (S→F→F→F→G hoặc tương tự); có
  thể đọc `argmax Q(s, ·)` tại từng ô để vẽ mũi tên chính sách và kiểm tra hướng đi triệt để.
- Với `is_slippery=True`, Q-value phản ánh xác suất/phần thưởng kỳ vọng nên đường đi có thể khác;
  kiểm tra bằng tỉ lệ thắng khi đánh giá greedy trên nhiều episode.
- Kiểm tra thêm shape `(n_states, n_actions)`, giá trị hữu hạn (không NaN), và Q ở trạng thái kết
  thúc không bị cập nhật sai.
