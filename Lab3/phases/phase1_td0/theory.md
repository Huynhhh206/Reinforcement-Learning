# Phase 1: TD(0) và Monte Carlo

## 1. Overview
- **Mục tiêu:** cài đặt và so sánh hai phương pháp **prediction** dưới cùng một policy cố định:
  TD(0) (cập nhật mỗi bước, bootstrapping) và Monte Carlo first-visit (cập nhật sau mỗi episode).
- **Môi trường:** `CartPole-v1`, state 4 chiều liên tục → rời rạc hoá thành tuple bin trước khi dùng
  bảng `V(s)`.
- **Input:** số episode, `alpha`, `gamma`, `seed`.
- **Output:** `V_TD`, `V_MC`, sai số `|V_TD(s) − V_MC(s)|` trung bình theo episode, biểu đồ sai
  số theo episode.
- **Liên kết:** thuật toán ở `algorithm.md`, câu hỏi ở `qa.md`; code chạy được tại
  `../../src/td_learning/td0.py`, rời rạc hoá tại `../../src/utils/discretization.py`
  (khung tại `../../src/td0.py`, `../../src/monte_carlo.py`).

## 2. Prediction vs Control
- **Prediction:** cho trước một chính sách cố định `π`, ước lượng hàm giá trị trạng thái `V^π(s)`
  — agent không cố gắng cải thiện chính sách.
- **Control:** vừa đánh giá vừa cải thiện chính sách để tìm chính sách tối ưu (n-step Q-learning ở
  Phase 2, Q-network ở Phase 3).
- Phase này là prediction: cả TD(0) và Monte Carlo cùng đánh giá **một policy random cố định**
  (chọn hành động ngẫu nhiên đều từ action space) trên CartPole.

## 3. Rời rạc hoá trạng thái CartPole
- CartPole có state liên tục `(x, ẋ, θ, θ̇)`, không thể lập bảng trực tiếp cho vô hạn giá trị.
- Hàm `discretize(state, bins=BINS, bounds=BOUNDS)`:
  - Clip từng chiều về khoảng `[low, high]`.
  - Chia khoảng thành `n_bins` phần đều nhau bằng `np.linspace(low, high, n_bins - 1)` và
    `np.digitize`; lấy chỉ số bin trong `[0, n_bins - 1]`.
  - Trả về tuple chỉ số 4 chiều (hashable để làm key dict `defaultdict(float)`).
- Mặc định `BINS = (6, 6, 6, 6)` → tối đa `6^4 = 1296` trạng thái rời rạc.
- `BOUNDS`: `(-2.4, 2.4)`, `(-3.0, 3.0)`, `(-0.209, 0.209)`, `(-3.5, 3.5)`. Vận tốc có thể vượt
  biên lý thuyết nên clip là cần thiết; biên góc sào lấy gần ngưỡng kết thúc episode (~12°).

## 4. TD(0) Prediction
Công thức cập nhật sau mỗi bước `(s, r, s', terminated)`:

```
V(s) ← V(s) + α · [ r + γ · V(s') − V(s) ]
```

- `r + γ · V(s')` là **TD target**; phần trong ngoặc là **TD error** `δ_t`.
- **Bootstrapping:** target dùng chính ước lượng `V(s')` hiện có thay vì chờ return thật đến cuối
  episode.
- Nếu `terminated`: không bootstrap, target `= r` (trạng thái kết thúc có giá trị 0).
- **Bias–variance:** TD(0) có **bias** do dùng ước lượng `V(s')` (có thể sai lúc đầu) nhưng
  **variance thấp** vì target chỉ phụ thuộc một bước ngẫu nhiên.
- **Online:** cập nhật được ngay sau từng bước, không cần chờ episode kết thúc → phù hợp môi
  trường dài/vô hạn hoặc học trực tuyến.

## 5. Monte Carlo Prediction (first-visit)
Sau khi episode kết thúc, tính return thật từ cuối về đầu:

```
G_t = r_{t+1} + γ · r_{t+2} + γ² · r_{t+3} + ...
```

Với mỗi trạng thái `s` xuất hiện lần đầu trong episode:

```
V(s) ← V(s) + α · [ G_t − V(s) ]
```

- Không bootstrap: target là return thật `G_t` thu được từ toàn bộ episode.
- **Không bias** (kỳ vọng của `G_t` đúng là `V^π(s)`) nhưng **variance cao** vì `G_t` phụ thuộc
  nhiều bước ngẫu nhiên, đặc biệt khi episode dài.
- **Offline theo episode:** phải đợi hết episode mới cập nhật được.
- Bản cài đặt hiện dùng `α` cố định (constant-α MC) và first-visit (bỏ qua các lần ghé thăm lại
  trong cùng episode), không dùng incremental average không hệ số α.

## 6. So sánh trực tiếp và cách đo sai số
- Script `td0.py` chạy **đồng thời** TD(0) và MC trên cùng trajectory của mỗi episode (cùng policy
  random, cùng seed) để so sánh công bằng:
  - TD(0) cập nhật từng bước trong lúc tương tác.
  - MC tích luỹ trajectory rồi cập nhật sau khi episode kết thúc.
- CartPole không có `V^π` chính xác để làm chuẩn (state liên tục, policy random), nên sai số được
  đo là `|V_TD(s) − V_MC(s)|` trung bình trên các state đã ghé thăm trong episode — phản ánh hai
  phương pháp có tiến gần nhau không, không phải sai số so với giá trị "đúng".
- Khi cả hai cùng hội tụ về `V^π` (xấp xỉ trên lưới rời rạc), sai số trung bình giữa chúng có xu
  hướng giảm dần theo số episode (kèm dao động do khám phá và α cố định).
- **Truncated vs terminated:** về lý thuyết, `terminated` không bootstrap còn `truncated` vẫn
  bootstrap. Script hiện tại gộp `done = terminated or truncated` và target `= r` khi `done`; với
  CartPole `truncated` chỉ xảy ra ở giới hạn 500 bước (thường sau khi policy đã giữ thăng bằng lâu)
  nên ảnh hưởng nhỏ, nhưng module khung `src/td0.py` nên tách rõ hai cờ.

## 7. Các yếu tố ảnh hưởng
- `α` lớn: hội tụ nhanh nhưng `V` dao động; `α` nhỏ: ổn định nhưng chậm.
- `γ` gần 1: giá trị trạng thái lớn hơn, lan truyền reward xa hơn; `γ` nhỏ: agent thiển cận.
- Reward thưa (CartPole thưởng `+1` mỗi bước khi còn sống): TD(0) lan truyền giá trị từng bước,
  gặp khó khi reward rất thưa hoặc episode dài.
- Số episode tăng: cả `V_TD` và `V_MC` tiến gần `V^π`, khoảng cách giữa chúng giảm dần và ổn định
  hơn (vẫn dao động do policy random cố định và α cố định).
