# Câu hỏi ôn tập Phase 2: n-step Q-learning

## Câu 1
Ý tưởng chính của n-step learning là gì?

**Trả lời:**
- Thay vì bootstrap ngay sau 1 bước (TD(0)) hay chờ toàn bộ episode (Monte Carlo), n-step dùng
  `n` reward thật đầu tiên rồi mới bootstrap bằng ước lượng giá trị hiện tại tại trạng thái sau
  `n` bước.
- Nó là cầu nối nội suy giữa TD(0) (`n = 1`) và Monte Carlo (`n` đủ dài bằng episode), cho phép
  cân bằng giữa bias và variance.

## Câu 2
n-step return khác gì so với return của TD(0) và Monte Carlo?

**Trả lời:**
- TD(0) return: `G_t^(1) = r_{t+1} + γ · V(s_{t+1})` (hoặc `max Q` trong Q-learning) — 1 reward +
  bootstrap.
- n-step return: `G_t^(n) = Σ_{i=0}^{n-1} γ^i r_{t+i+1} + γ^n · max_a Q(s_{t+n}, a)` — n reward
  thật + bootstrap 1 lần.
- Monte Carlo return: `G_t = Σ_{i=0}^{T-t-1} γ^i r_{t+i+1}` — toàn bộ reward thật tới cuối episode,
  không bootstrap. n-step trùng MC khi `t + n ≥ T` (cửa sổ bao hết episode còn lại).

## Câu 3
Khi n tăng, bias và variance thay đổi như thế nào?

**Trả lời:**
- `n` tăng → dùng nhiều reward thật hơn, ít phụ thuộc vào ước lượng `Q` (bootstrap) → **bias giảm**.
- Đổi lại target tích luỹ nhiều bước ngẫu nhiên → **variance tăng**.
- `n` quá lớn gần Monte Carlo: variance cao, học chậm, dao động mạnh; `n = 1`: bias cao nhất
  nhưng variance thấp nhất. `n` vừa phải (3–5) thường cân bằng.

## Câu 4
Giải thích công thức n-step return trong Q-learning.

**Trả lời:**

```
G_t^(n) = r_{t+1} + γ r_{t+2} + ... + γ^{n-1} r_{t+n} + γ^n · max_a Q(s_{t+n}, a)
```

- `r_{t+i}`: reward thật nhận được sau `i` bước (chiết khấu `γ^i`).
- `γ^n`: chiết khấu cho phần ước lượng tương lai sau `n` bước.
- `max_a Q(s_{t+n}, a)`: ước lượng giá trị tốt nhất giả định từ trạng thái `s_{t+n}` (off-policy,
  giống Q-learning). Nếu `t + n ≥ T` chạm cuối episode thì không cộng phần bootstrap này.
- Cập nhật: `Q(s_t, a_t) ← Q(s_t, a_t) + α · [G_t^(n) − Q(s_t, a_t)]`.

## Câu 5
Vai trò của max Q trong cập nhật là gì?

**Trả lời:**
- `max_a Q(s_{t+n}, a)` là bootstrap ước lượng giá trị tương lai tốt nhất sau cửa sổ `n` bước, thay
  cho phần reward chưa quan sát.
- Vì lấy `max` (hành động tốt nhất giả định) thay vì hành động thực tế sẽ chọn, thuật toán là
  **off-policy** (giống Q-learning), học hướng tới chính sách tham lam tối ưu.
- Nếu bỏ `max` và dùng `Q(s_{t+n}, a')` với `a'` theo ε-greedy thì sẽ thành n-step SARSA
  (on-policy).

## Câu 6
Tại sao n-step giúp lan truyền reward nhanh hơn TD(0)?

**Trả lời:**
- Mỗi lần cập nhật, n-step cộng trực tiếp `n` reward vào target thay vì chỉ 1 reward; thông tin
  thưởng đi xa hơn `n` bước trong một lần cập nhật.
- Trong môi trường reward thưa hoặc cần nhìn xa, tín hiệu tốt/xấu lan về các trạng thái trước đó
  nhanh hơn, giảm số lần lặp cần thiết để `Q` phản ánh các bước tương lai.

## Câu 7
Thiết kế cấu trúc n-step buffer gồm những thành phần nào?

**Trả lời:**
- Trong cài đặt theo episode (Sutton & Barto):
  - `states`: danh sách trạng thái đã rời rạc hoá `[s_0, ..., s_t]` (cần cả `s_{τ+n}` để
    bootstrap nếu chưa kết thúc).
  - `actions`: danh sách hành động `[a_0, ..., a_{t-1}]`.
  - `rewards`: danh sách reward `[r_1, ..., r_t]`.
  - `T`: thời điểm kết thúc episode (`inf` khi chưa kết thúc), `t`: bước hiện tại.
- Con trỏ/chỉ số cập nhật `τ = t − n + 1` xác định transition nào được cập nhật ở bước hiện tại.
- Nếu dùng rolling buffer cho môi trường dài, có thể dùng `deque(maxlen=n+1)` cho
  `(s, a, r, s')`; nhưng cài đặt hiện tại giữ toàn bộ episode vì đơn giản và cần xử lý các bước
  cuối.

## Câu 8
Làm thế nào để xử lý khi episode kết thúc trước khi đủ n bước?

**Trả lời:**
- Khi episode kết thúc, đặt `T = t + 1`; với mỗi `τ ≥ 0` còn lại, tính return chỉ trên các reward
  thật tới `min(τ + n, T) − 1`.
- Chỉ bootstrap nếu `τ + n < T`; nếu `τ + n ≥ T` thì cửa sổ đã chạm hết episode, không cộng
  `γ^n max Q` (tránh bootstrap từ trạng thái sau khi episode đã kết thúc).
- Tiếp tục vòng lặp cho tới khi `τ == T − 1` mới kết thúc episode, để mọi transition kể cả các
  bước cuối đều được cập nhật.

## Câu 9
Viết hàm tính n-step return từ buffer.

**Trả lời:**

```python
def n_step_return(rewards, bootstrap_q, gamma):
    """rewards: [r_{t+1}, ..., r_{t+n}] (hoac ngan hon neu het episode);
    bootstrap_q = max_a Q(s_{t+n}, a) neu con tuong lai, nguoc lai 0."""
    G = 0.0
    for r in reversed(rewards):
        G = r + gamma * G
    return G + (gamma ** len(rewards)) * bootstrap_q
```

- Cộng reward thật theo chiết khấu từ cuối về, sau đó thêm `γ^n · bootstrap_q` với `n =
  len(rewards)`.
- Khi episode kết thúc sớm, truyền `bootstrap_q = 0` và danh sách reward ngắn hơn `n`.

## Câu 10
So sánh với các giá trị n = 1, 3, 5: tốc độ học, độ ổn định.

**Trả lời:**
- `n = 1`: TD(0)/Q-learning một bước — học ổn định nhất theo từng cập nhật (variance thấp) nhưng
  lan reward chậm, cần nhiều episode để giữ sào lâu.
- `n = 3`: cân bằng — reward lan nhanh hơn `n = 1`, learning curve thường tăng sớm hơn và vẫn
  tương đối ổn định.
- `n = 5`: lan reward nhanh nhất trong ba giá trị, có thể đạt reward cao sớm hơn nhưng dao động
  mạnh hơn (variance cao), dễ bị ảnh hưởng bởi các bước cuối episode.
- Kết luận cuối cùng cần dựa trên biểu đồ `results/plots/nstep{n}_curve.png` và thống kê nhiều
  seed, vì chênh lệch có thể phụ thuộc seed và số episode.

## Câu 11
Khi n quá lớn, điều gì xảy ra?

**Trả lời:**
- Khi `n` tiến gần độ dài episode, n-step gần như Monte Carlo: target chứa nhiều reward thật, độ
  trễ cập nhật lớn hơn.
- Variance tăng mạnh làm `Q` dao động, hội tụ chậm; trên CartPole episode dài (tới 500 bước) nên
  `n` lớn khiến ít cập nhật cho mỗi bước và khó ổn định.
- Ngoài ra chi phí tính toán/lưu buffer tăng theo `n` và target ít dùng thông tin bootstrap hơn.

## Câu 12
So sánh n-step Q-learning với TD(0).

**Trả lời:**
- TD(0) Q-learning: `Q(s,a) ← Q + α[r + γ max Q(s',·) − Q]`, dùng 1 reward + bootstrap.
- n-step Q-learning: `Q(s,a) ← Q + α[Σ_{i=0}^{n-1} γ^i r_{t+i} + γ^n max Q(s_{t+n},·) − Q]`,
  dùng `n` reward + bootstrap.
- n-step tổng quát hoá TD(0) (`n = 1`); bias thấp hơn, lan reward nhanh hơn nhưng variance cao
  hơn và cần lưu buffer `n` bước.

## Câu 13
Khi nào nên chọn n nhỏ? Khi nào nên chọn n lớn?

**Trả lời:**
- Chọn `n` nhỏ khi: cần cập nhật nhanh, môi trường nhiễu mạnh, episode rất dài, ưu tiên độ ổn
  định và tiết kiệm bộ nhớ.
- Chọn `n` lớn khi: reward rất thưa hoặc cần nhìn xa, episode ngắn, muốn giảm bias của bootstrap
  (gần Monte Carlo).
- Thực tế nên quét vài giá trị (ví dụ `1, 3, 5`) và chọn theo đường learning curve/độ ổn định
  trên nhiều seed.

## Câu 14
n-step có phù hợp với môi trường dài episode không?

**Trả lời:**
- Có, nhưng có đánh đổi: n-step vẫn cập nhật trước khi hết episode (sau `n` bước) nên phù hợp hơn
  Monte Carlo, nhưng `n` lớn trên episode dài sẽ trì hoãn cập nhật, tăng variance và bộ nhớ.
- Với episode rất dài/continuing, nên chọn `n` nhỏ hoặc dùng buffer dạng trượt
  `deque(maxlen=n+1)` thay vì lưu cả episode; nếu `n` quá lớn thì lợi ích so với TD(0) không còn
  tương xứng chi phí.
