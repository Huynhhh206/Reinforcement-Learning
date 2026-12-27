# Phase 2: DQN cơ bản (4.2)

## 2.1. Từ Q-learning đến DQN

Q-learning cập nhật giá trị của từng cặp `(s, a)` theo công thức:

```
Q(s, a) ← Q(s, a) + α [ r + γ max_{a'} Q(s', a') − Q(s, a) ]
```

Với Q-network, ta không cập nhật ô bảng mà cập nhật trọng số `θ` để `Q_θ(s, a)` tiến tới
target TD:

```
y = r + γ max_{a'} Q(s', a')        (nếu transition không kết thúc)
y = r                                (nếu done)
Loss = ( y − Q_θ(s, a) )²
```

DQN dùng gradient descent (Adam) trên loss này. Đây là **off-policy**: hành vi khi thu thập dữ liệu
(ε-greedy) khác với chính sách tối ưu mà target mô tả (`max`), nhờ vậy vẫn học được từ dữ liệu
chứa bước khám phá.

## 2.2. Chọn hành động: ε-greedy

```
với xác suất ε:   a ~ Uniform({1..|A|})        (khám phá)
với xác suất 1−ε: a = argmax_a Q_θ(s, a)       (khai thác)
```

Trong code (`epsilon_greedy` trong `src/agents/dqn_agent.py`):

```python
def epsilon_greedy(q_network, state, epsilon, n_actions, rng, device):
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    with torch.no_grad():
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        return int(torch.argmax(q_network(state_t)).item())
```

- Lúc đầu `ε = 1.0` → gần như khám phá hoàn toàn.
- Sau mỗi episode: `ε ← max(ε_min, ε · ε_decay)` với `ε_min = 0.01`, `ε_decay = 0.995`.
  Sau 500 episode: `ε ≈ max(0.01, 0.995^500) ≈ 0.083`; sau ~920 episode chạm sàn 0.01.
- Dùng `np.random.default_rng(seed)` để tái lập hành vi khám phá.
- Khi đánh giá (Phase 5): đặt `ε = 0`, tắt cập nhật.

## 2.3. Target và loss

### Công thức

```
target = r + γ · (1 − done) · max_{a'} Q_target(s', a')
loss   = (target − Q(s, a))²
```

- `done = terminated or truncated` trong code: nếu episode kết thúc (kể cả hết giới hạn thời gian)
  thì không bootstrap từ `s'`, target chỉ còn `r`.
  *Lưu ý:* về lý thuyết, `truncated` (time limit) vẫn nên bootstrap vì `s'` chưa phải trạng thái kết
  thúc thật; code hiện gộp chung `terminated or truncated` nên có thể gây lệch nhẹ khi episode bị
  cắt do quá thời gian. Đây là điểm có thể cải thiện khi mở rộng.
- `max_{a'} Q_target(s', a')` được tính bằng một forward trên batch `s'`, lấy `.max(dim=1).values`.
- Loss là MSE trung bình trên mini-batch.
- Chỉ phần `Q(s, a)` được lan truyền gradient; target được tính trong `torch.no_grad()`.

### Đoạn code cập nhật

```python
q_values = q_network(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
with torch.no_grad():
    next_q = target_network(next_states_t).max(dim=1).values
    target = rewards_t + gamma * next_q * (1.0 - dones_t)

loss = F.mse_loss(q_values, target)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

`gather` chọn đúng cột Q-value tương ứng với action đã thực hiện `a`, tạo tensor shape `(B,)`.

### Ví dụ số

Giả sử một transition CartPole: `r = 1.0`, `γ = 0.99`, `done = 0`, `max_a' Q_target(s', a') = 15.2`,
`Q(s, a) = 16.0`.

```
y = 1.0 + 0.99 · 15.2 = 16.048
loss = (16.048 − 16.0)² ≈ 0.0023
```

Nếu `done = 1` (sào đổ): `y = 1.0`, `loss = (1.0 − 16.0)² = 225` → mạng bị kéo mạnh xuống.

## 2.4. Vòng lặp huấn luyện

```
for episode in 0..episodes-1:
    s ← env.reset(seed = seed + episode)
    while not done:
        a ← ε-greedy(s, Q)
        s', r, terminated, truncated ← env.step(a)
        done ← terminated or truncated
        [nếu replay bật: push (s, a, r, s', done) vào buffer, chờ đủ batch rồi sample]
        [nếu replay tắt: dùng chính transition (s, a, r, s', done)]
        tính Q(s, a), target y, loss MSE
        Adam step trên θ
        [nếu target network bật: mỗi target_update_every bước copy θ → θ⁻]
        s ← s'
    ε ← max(ε_min, ε · ε_decay)
```

Lưu ý: ở Phase 2 (chưa có replay, chưa có target network) thì mỗi bước chỉ train trên đúng
một transition vừa thu được và dùng chính `q_network` làm mạng target (target "di động").
Đó chính là các vấn đề mà Phase 3 và Phase 4 giải quyết.

## 2.5. Siêu tham số mặc định (`src/agents/dqn_agent.py`)

| Tham số | Mặc định | Ghi chú |
|---|---|---|
| `episodes` | 500 | Số episode |
| `gamma` | 0.99 | Hệ số chiết khấu |
| `lr` | 1e-3 | Adam |
| `batch_size` | 64 | Mini-batch (khi dùng replay) |
| `buffer_capacity` | 10000 | Kích thước replay buffer |
| `target_update_every` | 200 | Bước giữa hai lần đồng bộ target |
| `epsilon_start` | 1.0 | ε ban đầu |
| `epsilon_min` | 0.01 | Sàn ε |
| `epsilon_decay` | 0.995 | Suy giảm mỗi episode |
| `seed` | 42 | Seed tổng |

## 2.6. Vì sao dùng MSE loss?

- MSE `(y − Q(s,a))²` là ước lượng không chệch của gradient của lỗi bình phương lên hàm giá trị,
  phù hợp với việc hồi quy Q-value liên tục.
- Nhược điểm: nhạy với outlier (TD error lớn), có thể gây bất ổn. Biến thể phổ biến là
  Huber loss / smooth L1 (`F.smooth_l1_loss`) — cắt gradient tuyến tính khi sai số lớn.
- Lưu ý: loss giảm không đồng nghĩa policy tốt hơn ngay (xem Phase 5).

## 2.7. Tóm tắt

| Khái niệm | Công thức / vị trí |
|---|---|
| Hành vi | ε-greedy, ε giảm dần mỗi episode |
| Target | `r + γ(1−done) max_a' Q(s', a')` |
| Loss | MSE giữa `Q_θ(s,a)` và target |
| Cập nhật | `Adam(lr=1e-3)`, backprop trên `q_network` |
| Vấn đề còn lại | Tương quan dữ liệu (Phase 3), target không ổn định (Phase 4) |
