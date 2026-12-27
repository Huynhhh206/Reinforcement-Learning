# Phase 4: Target Network (4.4)

## 4.1. Vấn đề: target "di động"

Trong DQN cơ bản (chưa có target network), target được tính bằng chính mạng đang cập nhật `Q_θ`:

```
y = r + γ · max_{a'} Q_θ(s', a')
```

Với mỗi bước gradient trên `θ`, cả dự đoán `Q_θ(s, a)` lẫn target `y` đều thay đổi đồng thời.
Đây là bài toán hồi quy với **mục tiêu luôn di chuyển** (moving target):

- `θ` tăng → `Q_θ(s', a')` tăng → `y` tăng → mạng lại bị kéo tăng tiếp → vòng phản hồi dương,
  Q-value có thể phóng đại hoặc phân kỳ.
- Loss dao động mạnh, khó hội tụ; policy có thể đột ngột xấu đi.
- Đây là một phần của **deadly triad** (Sutton & Barto): off-policy + bootstrapping + function
  approximation khi kết hợp dễ gây mất ổn định/phân kỳ.

## 4.2. Ý tưởng: mạng target riêng

Dùng một bản sao của Q-network gọi là **target network** với tham số `θ⁻`:

- Khởi tạo `θ⁻ ← θ` (copy trọng số ban đầu).
- Tính target bằng mạng target, **không lan truyền gradient** qua đó:

  ```
  y = r + γ · (1 − done) · max_{a'} Q_{θ⁻}(s', a')
  ```

- Chỉ cập nhật mạng chính `Q_θ` bằng gradient descent.
- Định kỳ (mỗi `C` bước) **đồng bộ cứng** `θ⁻ ← θ`.

Nhờ vậy, trong khoảng giữa hai lần đồng bộ, target gần như **cố định** (quasi-fixed target), bài toán
trở thành hồi quy có mục tiêu ổn định hơn nhiều.

## 4.3. Cài đặt trong code

Trong `src/agents/dqn_agent.py`:

```python
if use_target_network:
    target_network = QNetwork(state_dim, n_actions).to(device)
    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()
else:
    target_network = q_network  # không dùng target network

# mỗi bước cập nhật:
with torch.no_grad():
    next_q = target_network(next_states_t).max(dim=1).values
    target = rewards_t + gamma * next_q * (1.0 - dones_t)

# sau optimizer.step() mỗi bước môi trường:
if use_target_network and global_step % target_update_every == 0:
    target_network.load_state_dict(q_network.state_dict())
```

Chi tiết quan trọng:

- `load_state_dict` sao chép toàn bộ trọng số và bias; sao chép trực tiếp trên cùng `device`.
- `target_network.eval()` tắt các thành phần chỉ dành cho train (không ảnh hưởng nhiều với MLP
  không có Dropout/BatchNorm, nhưng là thực hành đúng).
- `torch.no_grad()` đảm bảo không xây dựng đồ thị tính toán cho target → tiết kiệm bộ nhớ và
  tránh gradient chảy nhầm.
- `target_update_every = 200` bước môi trường (không phải 200 episode).
- Vì `global_step` bắt đầu từ 0 và được kiểm tra sau `optimizer.step()`, lần đồng bộ xảy ra ở
  bước 0 (lúc này hai mạng đã giống nhau), rồi ở các bước 200, 400, 600, ...
- Khi tắt (cờ `--no-target-network`), `target_network` là alias của `q_network` → target thay đổi
  mỗi bước. Dùng để làm ablation ở Phase 5.

## 4.4. Đánh đổi của tần suất đồng bộ `C`

| `C` | Ảnh hưởng |
|---|---|
| Nhỏ (ví dụ `C = 1`) | Target gần như đổi mỗi bước → gần với việc không có target network, mất lợi ích ổn định |
| Vừa phải (100–1000 bước; mặc định 200) | Cân bằng giữa ổn định và độ mới của target |
| Lớn (ví dụ `C = 10000`) | Target rất ổn định nhưng lạc hậu (stale) so với policy hiện tại → học chậm, dùng thông tin cũ lâu |

Biến thể phổ biến khác là **soft update (Polyak averaging)** thay vì copy cứng:

```
θ⁻ ← τ · θ + (1 − τ) · θ⁻        (ví dụ τ = 0.005)
```

mỗi bước, cho target trượt mượt thay vì nhảy bậc. Code hiện tại dùng **hard update** mỗi `C` bước.

## 4.5. Mối liên hệ với các phase khác

- Phase 2 cung cấp công thức target và loss; Phase 4 chỉ thay nguồn tính `Q(s', a')` từ `Q_θ` sang `Q_{θ⁻}`.
- Phase 3 (replay) và Phase 4 (target network) độc lập với nhau: có thể bật/tắt riêng qua
  `--no-replay`, `--no-target-network`.
- Hạn chế còn lại: `max` trên `Q_{θ⁻}` vẫn gây **overestimation bias** → Double DQN tách việc chọn
  action (mạng online) và đánh giá action (mạng target):

  ```
  y = r + γ · Q_{θ⁻}(s', argmax_{a'} Q_θ(s', a'))
  ```

  Đây là mở rộng tự nhiên của lab, không có trong code hiện tại.

## 4.6. Tóm tắt

| Khái niệm | Giá trị / vị trí |
|---|---|
| Mạng target | Bản sao `QNetwork` với tham số `θ⁻` |
| Khởi tạo | `target_network.load_state_dict(q_network.state_dict())` |
| Dùng khi tính target | `torch.no_grad()`, `.max(dim=1).values` |
| Chu kỳ đồng bộ | `target_update_every = 200` bước, hard copy |
| Cờ tắt | `--no-target-network` → dùng chung `q_network` |
| Lợi ích | Target ổn định, giảm dao động/phân kỳ |
| Mở rộng | Soft update (Polyak), Double DQN |
