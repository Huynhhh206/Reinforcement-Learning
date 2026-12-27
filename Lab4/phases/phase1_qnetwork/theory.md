# Phase 1: Q-network (4.1)

## 1.1. Vì sao cần xấp xỉ hàm Q?

Trong Q-learning dạng bảng (tabular), ta lưu giá trị `Q(s, a)` trong một bảng có kích thước
`|S| × |A|`. Cách này chỉ khả thi khi:

- không gian trạng thái hữu hạn và nhỏ;
- mỗi trạng thái là một chỉ số rời rạc.

Với các môi trường hiện đại như `CartPole-v1` (state 4 chiều liên tục: vị trí xe, vận tốc xe,
góc sào, vận tốc góc sào) hay `LunarLander-v3` (state 8 chiều liên tục), số trạng thái là vô hạn.
Nếu rời rạc hoá thô thì bảng vẫn bùng nổ theo số chiều (curse of dimensionality) và mất thông tin.
Do đó ta thay bảng bằng một **hàm có tham số** `Q_θ(s, a)` — ở đây là mạng nơ-ron — để:

- nhận state liên tục trực tiếp;
- **tổng quát hoá** (generalization): state gần nhau cho Q-value gần nhau, không cần gặp lại từng state;
- dùng chung một bộ trọng số `θ` cho mọi trạng thái.

## 1.2. Định nghĩa hàm xấp xỉ

Ta muốn xấp xỉ hàm Q tối ưu:

```
Q_θ(s, a) ≈ Q*(s, a) = max_π E[G_t | S_t = s, A_t = a]
```

Trong đó `θ` là toàn bộ trọng số và bias của mạng. Mạng nhận **state** `s ∈ R^d` và xuất ra
**một vector** gồm `|A|` giá trị:

```
Q_θ(s, ·) = [Q_θ(s, a_1), Q_θ(s, a_2), ..., Q_θ(s, a_|A|)] ∈ R^|A|
```

Thiết kế này (một lần forward cho ra Q của mọi action) có hai lợi ích:

- khi cần chọn action chỉ việc lấy `argmax` trên vector, không phải chạy mạng `|A|` lần;
- khi tính target `max_a' Q(s', a')` cũng chỉ cần một lần forward.

## 1.3. Kiến trúc mạng trong code

File `src/networks/q_network.py`:

```python
class QNetwork(nn.Module):
    def __init__(self, state_dim, n_actions, hidden_dim=128):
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

Sơ đồ:

```
state (B, state_dim)
   │  Linear(state_dim → 128) + bias
   ▼
 (B, 128) ── ReLU
   │  Linear(128 → 128) + bias
   ▼
 (B, 128) ── ReLU
   │  Linear(128 → n_actions) + bias
   ▼
Q(s, ·) (B, n_actions)
```

- **Input:** batch state `(B, state_dim)`.
- **Output:** `(B, n_actions)`, không có activation ở lớp cuối vì Q-value là số thực bất kỳ (có thể âm).
- `hidden_dim = 128` là mặc định, có thể đổi khi khởi tạo.

### Số lượng tham số

| Môi trường | `state_dim` | `n_actions` | Số tham số mạng (hidden=128) |
|---|---|---|---|
| CartPole-v1 | 4 | 2 | `4·128+128 + 128·128+128 + 128·2+2 = 17 410` |
| LunarLander-v3 | 8 | 4 | `8·128+128 + 128·128+128 + 128·4+4 = 18 180` |

## 1.4. Vai trò của các thành phần

### Lớp tuyến tính (`Linear`)
Thực hiện `z = W x + b`. Nếu chỉ xếp nhiều lớp tuyến tính thì hợp lại vẫn là một phép tuyến tính,
không biểu diễn được quan hệ phi tuyến giữa state và Q-value.

### Hàm kích hoạt ReLU
`ReLU(x) = max(0, x)`:

- tạo tính **phi tuyến**, giúp mạng xấp xỉ được các hàm phức tạp (quan hệ phi tuyến giữa vị trí/góc sào và phần thưởng);
- tính toán rẻ, gradient ổn định (1 với `x > 0`, 0 với `x < 0`), ít bão hoà hơn sigmoid/tanh;
- lưu ý: neuron chết (dying ReLU) nếu đầu vào luôn âm — có thể giảm thiểu bằng khởi tạo tốt hoặc LeakyReLU nếu cần.

### Lớp cuối tuyến tính
Không dùng ReLU/sigmoid ở output để không giới hạn miền giá trị Q và không làm mất thông tin chọn action.

## 1.5. Ví dụ số (minh hoạ một forward pass)

Với CartPole (`state_dim = 4`, `n_actions = 2`), một state đơn lẻ được đưa vào dưới dạng batch
`(1, 4)`, ví dụ `s = [0.03, -0.02, 0.04, 0.01]`. Kết quả forward có shape `(1, 2)`, ví dụ
`Q(s, ·) = [12.4, 10.8]`. Khi đó:

- `argmax = 0` → chọn action "đẩy xe sang trái";
- nếu đang học, target và loss (Phase 2) sẽ cập nhật để `Q(s, 0)` tiến gần giá trị đúng.

Lưu ý các giá trị trên chỉ mang tính minh hoạ; trọng số ban đầu là ngẫu nhiên nên Q-value lúc
đầu chưa có ý nghĩa.

## 1.6. Tóm tắt

| Khái niệm | Trong code |
|---|---|
| Hàm xấp xỉ Q | `QNetwork` trong `src/networks/q_network.py` |
| Input | state vector `(state_dim,)` hoặc batch `(B, state_dim)` |
| Output | Q-value cho từng action `(B, n_actions)` |
| Phi tuyến | `nn.ReLU` giữa các lớp |
| Lớp cuối | `nn.Linear(hidden_dim, n_actions)`, không activation |
| Vai trò | Xấp xỉ `Q*`, tổng quát hoá trên state liên tục |

## 1.7. Tài liệu liên quan

- Thuật toán các bước: `phases/phase1_qnetwork/algorithm.md`
- Câu hỏi ôn tập: `phases/phase1_qnetwork/qa.md`
- Notebook: `notebooks/01_qnetwork.ipynb`
- Test: `tests/test_q_network.py`
