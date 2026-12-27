# Phase 1 — Q-learning: Câu hỏi ôn tập

## Câu 1
**Q-table biểu diễn gì và có kích thước như thế nào trên FrozenLake 4x4?**

**Trả lời:**
- Q-table là ma trận `|S| × |A|`, mỗi phần tử `Q(s, a)` là ước lượng reward chiết khấu kỳ vọng
  khi ở trạng thái `s`, chọn hành động `a`, sau đó hành động tối ưu.
- FrozenLake 4x4 có `|S| = 16`, `|A| = 4` (trái, xuống, phải, lên), nên Q-table có shape `(16, 4)`.
- Hàng tương ứng trạng thái, cột tương ứng hành động; khởi tạo toàn 0 vì chưa có kinh nghiệm.

## Câu 2
**Giải thích từng thành phần trong công thức cập nhật Q-learning.**

**Trả lời:**

```
Q(s,a) ← Q(s,a) + α · [ r + γ · max_a' Q(s',a') − Q(s,a) ]
```

- `Q(s, a)`: ước lượng hiện tại của cặp trạng thái–hành động.
- `α ∈ (0, 1]`: learning rate, quyết định giá trị cũ được giữ bao nhiêu so với thông tin mới.
- `r`: reward tức thời sau khi thực hiện `a`.
- `γ ∈ [0, 1)`: hệ số chiết khấu, giảm trọng số của reward tương lai.
- `max_a' Q(s', a')`: ước lượng giá trị tốt nhất có thể có từ trạng thái kế tiếp `s'`.
- `r + γ · max_a' Q(s', a')`: TD target.
- `[target − Q(s, a)]`: TD error, sai lệch giữa target và ước lượng hiện tại.
- Nếu `s'` kết thúc (`terminated`), target là `r` (không bootstrap từ trạng thái kết thúc).

## Câu 3
**Vì sao Q-learning được gọi là phương pháp off-policy?**

**Trả lời:**
- Q-learning tách rời hai chính sách:
  - **Behavior policy:** chính sách dùng để chọn hành động tương tác với môi trường (thường là
    ε-greedy, có khám phá ngẫu nhiên).
  - **Target policy:** chính sách được đánh giá/cải thiện, luôn chọn hành động tốt nhất giả định
    `argmax_a' Q(s', a')` qua phép `max`.
- Vì target dùng `max_a' Q(s', a')` thay vì giá trị của hành động thực tế sẽ chọn, quá trình học
  không phụ thuộc vào chính sách đang hành động. Agent có thể học `Q*` ngay cả khi đang khám phá
  hoặc khi dữ liệu sinh ra bởi chính sách khác.

## Câu 4
**Vai trò của ε-greedy là gì? Nếu ε luôn bằng 0 hoặc luôn bằng 1 thì sao?**

**Trả lời:**
- ε-greedy cân bằng **exploration** (với xác suất `ε` chọn ngẫu nhiên) và **exploitation**
  (với xác suất `1−ε` chọn `argmax Q`).
- `ε = 1` suốt quá trình: agent chỉ đi ngẫu nhiên, không bao giờ khai thác Q-table đã học → không
  học được chính sách tốt.
- `ε = 0` ngay từ đầu: agent chỉ khai thác các giá trị 0 ban đầu (hoặc đường đi đầu tiên tìm
  được) → dễ mắc kẹt ở chính sách kém, không khám phá đủ trạng thái.
- Thực tế nên bắt đầu `ε` lớn rồi giảm dần: `ε ← max(ε_min, ε · decay)` sau mỗi episode.

## Câu 5
**Vì sao khi nhiều action có cùng Q-value cần phá đồng điểm ngẫu nhiên thay vì dùng `np.argmax`?**

**Trả lời:**
- Lúc khởi tạo Q-table toàn 0 hoặc ở nhiều trạng thái chưa được học, mọi action có cùng giá trị.
- `np.argmax` luôn trả về chỉ số action đầu tiên (0 = trái), khiến agent luôn chọn cùng một hành
  động và khám phá thiên lệch.
- Chọn ngẫu nhiên trong tập action đạt giá trị lớn nhất giúp khám phá đều hơn, giảm thiên lệch
  do thứ tự hành động.

## Câu 6
**Xử lý trạng thái kết thúc khi cập nhật Q như thế nào? Phân biệt `terminated` và `truncated`.**

**Trả lời:**
- Khi `terminated = True` (tới đích hoặc rơi hố), trạng thái kế tiếp là trạng thái kết thúc và
  không có tương lai: target `= r`, **không** cộng `γ · max Q(s', ·)`.
- Khi `truncated = True` (hết giới hạn bước nhưng episode chưa kết thúc thật sự), về lý thuyết
  vẫn bootstrap bình thường vì `s'` vẫn có giá trị tương lai.
- Code CLI hiện tại gộp `done = terminated or truncated` và không bootstrap khi `done`; với
  FrozenLake điều này hầu như không ảnh hưởng vì episode kết thúc do `terminated` và Q của trạng
  thái cuối bằng 0. Khi hoàn thiện module khung nên tách rõ hai cờ.

## Câu 7
**Ảnh hưởng của α, γ và reward thưa (sparse reward) tới quá trình học?**

**Trả lời:**
- `α` lớn: học nhanh nhưng Q dao động mạnh, kém ổn định; `α` nhỏ: ổn định nhưng hội tụ chậm.
- `γ` gần 1: agent coi trọng reward tương lai, phù hợp FrozenLake vì chỉ có reward `+1` ở cuối
  episode; `γ` nhỏ: agent thiển cận, khó lan truyền giá trị về các bước đầu.
- Reward thưa khiến hầu hết transition có `r = 0`; giá trị chỉ lan dần theo số lần tới đích, nên
  cần nhiều episode (hàng nghìn) và learning curve thường dao động mạnh trước khi tăng rõ.
- Cải thiện: tăng số episode, chỉnh `epsilon_decay`, hoặc dùng reward shaping (nếu đề cho phép).

## Câu 8
**Làm thế nào đánh giá chính sách học được và vì sao cần nhiều seed?**

**Trả lời:**
- Đánh giá bằng chính sách tham lam `a = argmax_a Q(s, a)` (`ε = 0`), không cập nhật Q-table,
  chạy nhiều episode và tính tỉ lệ thắng/reward trung bình.
- Mỗi seed ảnh hưởng chuỗi random của reset môi trường, action khám phá, tie-breaking; đặc biệt
  khi `is_slippery=True` kết quả một seed có thể may mắn hoặc xui.
- Chạy nhiều seed (ví dụ `SEEDS = (0,1,2,3,4)`) và báo cáo trung bình ± độ lệch chuẩn giúp kết
  luận đáng tin cậy hơn, tránh kết luận từ một lần chạy.
