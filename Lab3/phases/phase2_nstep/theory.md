# Phase 2: n-step Q-learning

## 1. Overview
- **Mục tiêu:** cài đặt n-step Q-learning trên `CartPole-v1` (state đã rời rạc hoá), hiểu cách
  nội suy giữa TD(0) một bước và Monte Carlo, so sánh `n = 1, 3, 5`.
- **Input:** `n_step`, `episodes`, `alpha`, `gamma`, `epsilon_decay`, `seed`.
- **Output:** bảng `Q`, reward từng episode, learning curve `results/plots/nstep{n}_curve.png`.
- **Liên kết:** thuật toán ở `algorithm.md`, câu hỏi ở `qa.md`; code chạy được tại
  `../../src/nstep/nstep_qlearning.py`, rời rạc hoá tại `../../src/utils/discretization.py`
  (khung tại `../../src/nstep_qlearning.py`).

## 2. Ý tưởng chính
- TD(0) (n = 1) chỉ nhìn 1 reward rồi bootstrap ngay → bias cao nếu `Q` ban đầu kém, nhưng
  variance thấp và cập nhật nhanh.
- Monte Carlo nhìn toàn bộ reward thật tới hết episode (`n = T − t`) → không bias nhưng variance
  cao và phải đợi episode kết thúc.
- **n-step Q-learning** lấy trung gian: dùng `n` reward thật đầu tiên, sau đó bootstrap bằng
  `max_a Q(s_{t+n}, a)`:

```
G_t^(n) = r_{t+1} + γ r_{t+2} + ... + γ^{n-1} r_{t+n} + γ^n · max_a Q(s_{t+n}, a)
Q(s_t, a_t) ← Q(s_t, a_t) + α · [ G_t^(n) − Q(s_t, a_t) ]
```

- `n = 1`: `G_t^(1) = r_{t+1} + γ max_a Q(s_{t+1}, a)` — chính là Q-learning một bước.
- `n` rất lớn (đủ dài bằng độ dài episode): không còn bootstrap, xấp xỉ Monte Carlo control.
- Vì target dùng `max_a Q(s_{t+n}, a)`, thuật toán vẫn mang tính **off-policy** (behavior policy
  ε-greedy, target policy tham lam).

## 3. Bias–variance khi thay đổi n
- `n` nhỏ: nhiều bootstrap → **bias cao hơn**, **variance thấp hơn**, cập nhật sớm và nhanh.
- `n` lớn: ít bootstrap hơn, dùng nhiều reward thật → **bias giảm**, **variance tăng** (tích luỹ
  nhiều bước ngẫu nhiên), cần chờ đủ thông tin hơn.
- `n` quá lớn (gần độ dài episode): gần Monte Carlo, học chậm, dao động mạnh, đặc biệt trên
  CartPole vì episode có thể dài tới 500 bước.
- `n` vừa phải (ví dụ 3–5) thường cân bằng: reward lan truyền nhanh hơn TD(0) mà vẫn ổn định.
- Lựa chọn `n`: nhỏ khi môi trường nhiễu mạnh/cần học nhanh, lớn khi reward rất thưa và episode
  ngắn; không có giá trị tốt nhất cho mọi bài toán, cần thực nghiệm (`N_VALUES = (1, 3, 5)`).

## 4. Cấu trúc n-step buffer và xử lý cuối episode
- Trong cài đặt theo Sutton & Barto (Ch. 7), thời điểm `t` lưu `states[t]`, `actions[t]`,
  `rewards[t]`; `T` là thời điểm kết thúc episode (`inf` khi chưa kết thúc).
- Tại mỗi bước `t`, sau khi có transition, xét chỉ số cập nhật `τ = t − n + 1`:
  - Nếu `τ ≥ 0`, tính `G` cộng các reward thật từ `τ` đến `min(τ + n, T) − 1`.
  - Chỉ cộng bootstrap `γ^n max_a Q(s_{τ+n}, a)` nếu `τ + n < T` (cửa sổ chưa vượt quá kết thúc
    episode).
  - Cập nhật `Q(s_τ, a_τ) ← Q + α(G − Q)`.
- Khi episode kết thúc (`T` hữu hạn), vòng lặp vẫn tiếp tục xử lý các `τ` còn lại cho tới
  `τ = T − 1`, với `min(τ + n, T)` cắt cửa sổ tại `T` — tức các bước cuối episode dùng return thật
  ngắn hơn `n`, không bootstrap từ trạng thái sau khi episode đã kết thúc.
- Buffer có thể là danh sách đơn giản (`states, actions, rewards`) cho mỗi episode vì dữ liệu chỉ
  cần trong phạm vi episode.

## 5. Hành vi trên CartPole
- Với `n = 1`: giống Q-learning một bước trên bảng rời rạc; reward `+1` mỗi bước được lan dần.
- Với `n = 3, 5`: reward của nhiều bước được cộng trực tiếp vào target, giúp lan truyền tín hiệu
  nhanh hơn tới các trạng thái trước đó, có thể học nhanh hơn nhưng đường learning curve dao động
  hơn.
- Ở cuối episode (sào đổ hoặc vượt giới hạn 500 bước), các bước gần cuối dùng cửa sổ ngắn hơn `n`
  và không bootstrap khi đã `terminated`.
- `epsilon` giảm sau mỗi episode (`ε ← max(0.01, 0.995 · ε)` mặc định trong script). Chọn action
  theo ε-greedy trên Q-table dạng dict `(state, action) → giá trị`.
