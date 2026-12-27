# Phase 3: Experience Replay (4.3)

## 3.1. Vấn đề khi học trực tiếp theo từng bước

Trong DQN cơ bản (không replay), mỗi bước môi trường cho một transition
`(s_t, a_t, r_t, s_{t+1}, done_t)` và mạng được cập nhật ngay trên transition đó.

Vấn đề chính là **tương quan dữ liệu**:

- Các state liên tiếp trong cùng một episode rất giống nhau: `s_{t+1}` chỉ khác `s_t` một chút
  (xe dịch một chút, sào nghiêng thêm vài độ). Vì vậy các cặp `(state, target)` đưa vào mạng
  gần như lặp lại cùng một vùng dữ liệu.
- Giả định của SGD là các mẫu lấy **độc lập cùng phân phối (i.i.d.)**. Dữ liệu liên tiếp vi phạm
  giả định này: gradient bị lệch theo chiều của episode hiện tại, mạng học thuộc lòng đoạn vừa trải
  qua rồi "quên" những gì học ở episode/đoạn khác (catastrophic forgetting).
- Mỗi transition chỉ được dùng **một lần** rồi bỏ → hiệu quả mẫu thấp với môi trường thu thập đắt.
- Nếu target thay đổi theo từng bước và mẫu lại tương quan, gradient dễ dao động, khó hội tụ.

## 3.2. Ý tưởng của Experience Replay

Lưu các transition đã trải nghiệm vào một bộ nhớ (buffer), sau đó lấy mẫu **ngẫu nhiên** một
mini-batch để huấn luyện:

```
ReplayBuffer: lưu (s, a, r, s', done)
Sample: chọn ngẫu nhiên nhiều transition từ nhiều thời điểm, nhiều episode khác nhau
```

- Trộn lẫn các trải nghiệm rời rạc → phá tương quan thời gian, batch gần i.i.d. hơn.
- Mỗi transition có thể được dùng nhiều lần → tăng hiệu quả mẫu.
- Có thể tái sử dụng dữ liệu cũ, giúp học ổn định và mượt hơn.
- Khả thi trong DQN vì DQN là thuật toán **off-policy**: target dùng `max`, không phụ thuộc việc
  action được chọn bởi policy nào; dữ liệu cũ từ policy kém hơn vẫn dùng để cập nhật Q* được.

## 3.3. Cài đặt `ReplayBuffer`

File `src/buffer/replay_buffer.py`:

```python
class ReplayBuffer:
    def __init__(self, capacity=10000, seed=42):
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = self.rng.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)
```

Chi tiết:

- `deque(maxlen=capacity)`: hàng đợi hai đầu. Khi đầy, `append` tự động loại transition **cũ nhất**
  (FIFO), nên bộ nhớ luôn bị chặn trên ở `capacity` phần tử.
- `push`: lưu một tuple 5 thành phần; `done` thường là `0.0/1.0` (float).
- `sample(batch_size)`: `random.Random(seed).sample` chọn **không hoàn lại** (không trùng phần tử
  trong cùng batch), trả về `batch_size` tuple ngẫu nhiên. `zip(*batch)` tách thành 5 mảng; mỗi mảng
  được chuyển thành NumPy array với dtype phù hợp cho PyTorch.
- `seed` riêng cho buffer giúp tái lập thứ tự lấy mẫu mà không ảnh hưởng RNG của NumPy/action.
- `__len__` cho phép kiểm tra `len(buffer) >= batch_size` trước khi sample.

## 3.4. Vòng lặp có Experience Replay

```
mỗi bước môi trường:
    buffer.push(s, a, r, s', done)
    nếu len(buffer) >= batch_size:
        states, actions, rewards, next_states, dones ← buffer.sample(batch_size)
        tính target, loss, cập nhật mạng
```

- Giai đoạn "khởi động" (warm-up): chưa đủ `batch_size` mẫu thì chỉ thu thập, chưa train
  (`can_train = len(buffer) >= batch_size`).
- Chỉ cần một lần `sample` cho mỗi bước môi trường (code hiện tại), nên mỗi transition có thể được
  dùng lại nhiều lần qua nhiều bước khác nhau.
- Ước lượng bộ nhớ: `capacity = 10 000`, mỗi state CartPole là 4 float32 (16 byte) + bản copy
  `next_state` + vài số → khoảng vài MB, rất nhẹ. Với state ảnh (ví dụ 84×84×4 uint8) thì
  `capacity` cần nhỏ hơn nhiều hoặc lưu dạng nén.

## 3.5. Capacity ảnh hưởng thế nào?

| Capacity | Ảnh hưởng |
|---|---|
| Quá nhỏ | Buffer nhanh đầy, transition cũ bị đẩy ra liên tục → batch gần như lại tương quan theo thời gian; dữ liệu đa dạng kém; dễ quên kinh nghiệm tốt |
| Quá lớn | Tốn RAM; dữ liệu rất cũ có thể lỗi thời so với policy hiện tại (off-policy distribution shift), học chậm hơn; với môi trường đơn giản có thể không cần |
| Vừa phải (10⁴–10⁶ tuỳ môi trường) | Cân bằng giữa đa dạng và độ mới; thường là lựa chọn mặc định 10 000 trong lab |

## 3.6. Hạn chế và mở rộng

- **Uniform sampling** trong code coi mọi transition quan trọng như nhau. Thực tế transition có
  TD error lớn thường đáng học hơn → **Prioritized Experience Replay (PER)** lấy mẫu theo xác suất
  tỉ lệ với `|TD error|^α` kèm importance-sampling weights.
- **Stale data:** với buffer lớn, dữ liệu cũ có thể không còn phản ánh policy hiện tại → có thể
  dùng buffer nhỏ hơn, giới hạn thời gian sống hoặc n-step return.
- **N-step replay / frame stacking:** lưu thêm thông tin nhiều bước hoặc ảnh chồng để giữ thông tin
  chuyển động.
- Trong code, cờ `--no-replay` tắt buffer để so sánh (ablation ở Phase 5).

## 3.7. Tóm tắt

| Khái niệm | Giá trị / vị trí |
|---|---|
| Cấu trúc dữ liệu | `deque(maxlen=capacity)` |
| Capacity mặc định | 10 000 |
| Lưu gì | `(s, a, r, s', done)` |
| Lấy mẫu | Ngẫu nhiên không hoàn lại, `batch_size = 64` |
| Điều kiện train | `len(buffer) >= batch_size` |
| Lợi ích | Phá tương quan, tái sử dụng dữ liệu, ổn định hơn |
| Mở rộng | PER, N-step replay |
