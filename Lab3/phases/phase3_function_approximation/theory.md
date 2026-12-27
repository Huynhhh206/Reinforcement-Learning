# Phase 3: Q-function Approximation

## 1. Overview
- **Mục tiêu:** thay Q-table bằng mạng nơ-ron `Q_θ(s,a)` để xử lý state liên tục của CartPole,
  huấn luyện trực tuyến bằng TD target và MSE loss.
- **Input:** `episodes`, `gamma`, `lr`, `epsilon` schedule, `seed`; state CartPole 4 chiều liên tục.
- **Output:** mô hình `QNetwork`, reward theo episode, loss theo episode, biểu đồ reward và loss.
- **Liên kết:** thuật toán ở `algorithm.md`, câu hỏi ở `qa.md`; code chạy được tại
  `../../src/function_approximation/q_network.py` và
  `../../src/function_approximation/train_qnetwork.py` (khung tại
  `../../src/q_function_approximation.py`, `../../core/networks/q_network.py`).

## 2. Vì sao cần function approximation?
- Q-table chỉ dùng được khi không gian trạng thái hữu hạn, rời rạc và nhỏ.
- CartPole có state liên tục `(x, ẋ, θ, θ̇) ∈ R^4` → vô hạn trạng thái. Ở Phase 1–2 phải rời rạc
  hoá thành `6^4 = 1296` bin, làm mất thông tin và không tổng quát hoá giữa các trạng thái gần
  nhau.
- **Function approximation:** dùng hàm có tham số `θ` (mạng nơ-ron) xấp xỉ:

```
Q_θ(s, a) ≈ Q*(s, a)
```

Ưu điểm: nhận trực tiếp state liên tục, **tổng quát hoá** (state gần nhau có Q gần nhau), dùng
chung trọng số cho mọi trạng thái, số tham số không tăng theo kích thước không gian trạng thái.

## 3. Kiến trúc Q-network trong code
File `src/function_approximation/q_network.py`:

```python
class QNetwork(nn.Module):
    def __init__(self, state_dim=4, n_actions=2, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, state):
        return self.net(state)
```

- **Input:** state vector batch `(B, 4)`.
- **Output:** `(B, 2)` — mỗi node là Q-value cho một hành động (0 = đẩy trái, 1 = đẩy phải).
- Output layer không có activation vì Q-value là số thực bất kỳ (có thể âm).
- **ReLU** tạo phi tuyến giữa các lớp ẩn, giúp mạng xấp xỉ hàm phi tuyến phức tạp; nếu chỉ có
  Linear nối tiếp thì cả mạng tương đương một hàm tuyến tính.
- Một lần forward cho ra Q của mọi action → chọn action bằng `argmax` / tính target bằng `max`
  chỉ cần một lần forward.

## 4. Huấn luyện Q-network (TD control)
- Chọn action ε-greedy dựa trên `Q_θ(s, ·)`; `ε` giảm sau mỗi episode
  (`ε ← max(0.01, 0.99 · ε)` trong script).
- Mỗi bước, lưu `(s, a, r, s', done)`. Tính target không gradient:

```
y = r                               nếu done (terminated/truncated trong script)
y = r + γ · max_a' Q_θ(s', a')      nếu chưa kết thúc
```

- Loss MSE giữa Q dự đoán cho action đã chọn và target:

```
L(θ) = ( y − Q_θ(s, a) )²
```

- Backpropagation + Adam (`lr = 1e-3`), cập nhật **ngay sau mỗi transition** (online).
- Script hiện tại **chưa dùng replay buffer và target network** — đó là hai kỹ thuật của Lab 4.
  Hệ quả: target `y` thay đổi liên tục theo cùng mạng đang train (không ổn định, dễ "quên" kinh
  nghiệm cũ, learning curve dao động mạnh) — minh hoạ cho **deadly triad** (bootstrapping +
  off-policy + function approximation) ở mức cơ bản.
- Loss được ghi trung bình theo episode (`total_loss / max(steps, 1)`) để vẽ biểu đồ.

## 5. Cách đọc loss và reward
- **Loss thấp/giảm ổn định** chỉ cho biết `Q_θ(s,a)` khớp target hiện tại; vì target cũng do mạng
  sinh ra nên loss có thể giảm mà chưa chắc chính sách tốt — cần xem đồng thời reward.
- **Reward tăng theo episode** là dấu hiệu agent giữ sào lâu hơn (thưởng `+1` mỗi bước còn sống),
  chính sách tốt hơn.
- Loss dao động mạnh hoặc reward không tăng: có thể do learning rate quá cao, mạng chưa đủ thời
  gian huấn luyện (300 episode có thể chưa đủ), hoặc thiếu target network/replay buffer khiến học
  không ổn định.
- Chọn action khi đánh giá: dùng `argmax` của `Q_θ(s, ·)` (`ε = 0`), không cập nhật mạng.

## 6. Giới hạn và liên hệ Lab 4
- Q-table: chính xác trên state rời rạc nhỏ, hội tụ có đảm bảo hơn nhưng không tổng quát hoá và
  bùng nổ khi state liên tục/nhiều chiều.
- Q-network: tổng quát hoá tốt, học được biểu diễn trực tiếp từ state liên tục, nhưng kém ổn
  định khi kết hợp bootstrapping + off-policy; cần replay buffer và target network (Lab 4) để ổn
  định huấn luyện.
