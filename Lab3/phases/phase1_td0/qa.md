# Câu hỏi ôn tập Phase 1: TD(0) và Monte Carlo

## Câu 1
Bootstrapping trong TD Learning là gì? Vì sao TD không cần đợi đến cuối episode?

**Trả lời:**
- Bootstrapping là dùng **ước lượng hiện tại** của hàm giá trị tại trạng thái kế tiếp `V(s')`
  để tạo target thay vì chờ return thật `G_t` từ cuối episode:
  `target = r + γ · V(s')`.
- TD(0) cập nhật ngay sau mỗi bước vì target chỉ cần `r` và `V(s')` (đã có trong bảng giá trị),
  không phụ thuộc các bước tương lai. Nhờ vậy TD học online, áp dụng được cho episode dài hoặc
  không kết thúc, nhưng target ban đầu có bias vì `V(s')` chưa chính xác.

## Câu 2
So sánh cách cập nhật của TD(0) với Monte Carlo Prediction.

**Trả lời:**
- **TD(0):** cập nhật mỗi bước, target `r + γV(s')`, bootstrap từ ước lượng hiện tại.
  `V(s) ← V(s) + α[r + γV(s') − V(s)]`.
- **Monte Carlo:** đợi hết episode, tính return thật `G_t = Σ γ^k r_{t+k+1}`, cập nhật
  `V(s) ← V(s) + α[G_t − V(s)]` (bản cài đặt dùng first-visit).
- Khác biệt cốt lõi: TD bootstrap và online theo từng bước; MC không bootstrap và offline theo
  episode. Trong script so sánh, cả hai dùng chung trajectory và policy random cố định để công bằng.

## Câu 3
TD(0) có bias và variance như thế nào so với Monte Carlo?

**Trả lời:**
- **TD(0):** có **bias** (target phụ thuộc `V(s')` đang được ước lượng, lúc đầu sai) nhưng
  **variance thấp** (target chỉ chứa một reward và một ước lượng, ít ngẫu nhiên tích luỹ).
- **Monte Carlo:** **không bias** (kỳ vọng của return thật `G_t` đúng bằng `V^π(s)`) nhưng
  **variance cao** (return phụ thuộc toàn bộ chuỗi ngẫu nhiên đến cuối episode, episode dài càng
  tích luỹ nhiễu).
- Bias của TD giảm dần khi ước lượng `V` hội tụ; trên thực tế TD thường hội tụ nhanh hơn trong
  các bài toán như CartPole.

## Câu 4
Vì sao TD Learning phù hợp với môi trường online hơn Monte Carlo?

**Trả lời:**
- TD cập nhật ngay sau mỗi transition, không cần lưu cả episode hay chờ episode kết thúc → dùng
  được cho môi trường không có trạng thái kết thúc (continuing tasks) hoặc episode rất dài.
- TD học được ngay khi agent đang tương tác (online, dữ liệu đến đâu cập nhật đến đó), bộ nhớ yêu
  cầu thấp; MC phải tích luỹ toàn bộ trajectory mới tính được return.

## Câu 5
Giải thích ý nghĩa từng thành phần trong công thức cập nhật TD(0).

**Trả lời:** `V(s) ← V(s) + α · [ r + γV(s') − V(s) ]`

- `V(s)`: ước lượng giá trị trạng thái hiện tại.
- `α`: learning rate, mức độ cập nhật theo TD error.
- `r`: reward nhận được sau hành động tại `s`.
- `γ`: hệ số chiết khấu.
- `V(s')`: ước lượng giá trị trạng thái kế tiếp (bootstrap).
- `r + γV(s')`: TD target.
- `δ = r + γV(s') − V(s)`: TD error, hướng và độ lớn cần điều chỉnh `V(s)`.

## Câu 6
Nếu learning rate quá lớn hoặc quá nhỏ thì ảnh hưởng gì đến hội tụ?

**Trả lời:**
- `α` quá lớn: mỗi lần cập nhật nhảy xa theo target nhiễu → `V` dao động mạnh, có thể phân kỳ
  hoặc không ổn định, sai số TD–MC không giảm đều.
- `α` quá nhỏ: cập nhật rất chậm, cần nhiều episode mới hội tụ, đường sai số giảm chậm.
- `α` vừa phải (ví dụ 0.1) cân bằng tốc độ và độ ổn định; lý thuyết yêu cầu `α` giảm dần (hoặc
  đủ nhỏ) để hội tụ chắc chắn.

## Câu 7
Khi gamma tiến gần 1, giá trị trạng thái thay đổi như thế nào?

**Trả lời:**
- `γ → 1`: agent coi trọng reward ở xa gần như ngang reward hiện tại, return chứa nhiều bước hơn
  nên `V(s)` thường lớn hơn (với CartPole, tổng reward kỳ vọng tăng).
- Thông tin/thưởng tương lai lan truyền xa hơn theo thời gian; đổi lại variance của return cũng
  tăng và hội tụ có thể chậm hơn.
- `γ` nhỏ làm agent thiển cận, ưu tiên reward trước mắt.

## Câu 8
Cài đặt bảng giá trị V(s) cho môi trường CartPole như thế nào khi state là continuous?

**Trả lời:**
- Rời rạc hoá state liên tục 4 chiều thành tuple chỉ số bin bằng `discretize`: clip từng chiều về
  `BOUNDS`, chia đều thành `BINS` mức (mặc định `6^4 = 1296` bin).
- Dùng từ điển `defaultdict(float)` với key là tuple bin (hoặc mảng shape `(6,6,6,6)`) làm bảng
  `V(s)`; trạng thái chưa ghé thăm có giá trị mặc định 0.
- Ưu điểm: đơn giản, tra cứu O(1); nhược điểm: mất thông tin do gộp state, số bin tăng theo hàm
  mũ số chiều. Đây là lý do Phase 3 chuyển sang xấp xỉ hàm bằng mạng nơ-ron.

## Câu 9
Viết hàm update TD(0) và giải thích từng dòng code.

**Trả lời:**

```python
def td0_update(V, s, r, s_next, terminated, alpha, gamma):
    # Không bootstrap nếu trạng thái kết thúc; nếu không, dùng ước lượng V(s_next)
    target = r if terminated else r + gamma * V[s_next]
    # Điều chỉnh V(s) theo hướng TD target, bước nhỏ alpha
    V[s] += alpha * (target - V[s])
    return V[s]
```

- `target`: TD target; `terminated=True` thì chỉ có reward ngay lập tức.
- `alpha * (target - V[s])`: TD error nhân learning rate.
- Trả về giá trị mới của `V[s]` (tiện cho test/kiểm tra).

## Câu 10
Làm thế nào để discretize state trong CartPole?

**Trả lời:**
- Với mỗi chiều của state `(x, ẋ, θ, θ̇)`, xác định khoảng `(low, high)`:
  `(-2.4, 2.4)`, `(-3.0, 3.0)`, `(-0.209, 0.209)`, `(-3.5, 3.5)`.
- Clip giá trị về khoảng đó để xử lý giá trị ngoài biên (vận tốc có thể rất lớn).
- Tạo các biên `np.linspace(low, high, n_bins - 1)` và dùng `np.digitize(clipped, edges)` để lấy
  chỉ số bin trong `[0, n_bins - 1]`; ghép 4 chỉ số thành tuple.
- Chọn số bin vừa đủ mịn để học được chính sách (ví dụ 6 mỗi chiều) nhưng không quá nhiều khiến
  bảng thưa.

## Câu 11
So sánh TD(0) với Monte Carlo theo: tốc độ hội tụ, độ ổn định.

**Trả lời:**
- **Tốc độ hội tụ:** TD(0) thường hội tụ nhanh hơn trên môi trường như CartPole vì cập nhật liên
  tục từng bước, lan truyền thông tin dần; MC chỉ cập nhật sau mỗi episode và cần nhiều episode để
  trung bình hoá return.
- **Độ ổn định:** TD(0) ổn định hơn theo từng cập nhật (variance thấp) dù có bias; MC dao động lớn
  hơn vì return phụ thuộc toàn episode (variance cao), đặc biệt khi episode dài hoặc policy ngẫu
  nhiên.
- Thực nghiệm: xem sai số `|V_TD − V_MC|` giảm dần theo episode trong `results/plots/td0_vs_mc_error.png`.

## Câu 12
Khi số episode tăng, sai số giữa V(s) và giá trị thực thay đổi ra sao?

**Trả lời:**
- Về lý thuyết, `V_TD` và `V_MC` đều tiến gần `V^π` nên sai số so với giá trị thực giảm dần theo
  số episode (với lưới rời rạc cố định và `α` phù hợp).
- Trong script, không có `V^π` chính xác nên sai số được thay bằng `|V_TD − V_MC|`; sai số này
  cũng giảm dần khi cả hai hội tụ, nhưng không về 0 tuyệt đối vì các yếu tố ngẫu nhiên, `α` cố
  định và nhiều trạng thái ít được ghé thăm.

## Câu 13
Vẽ learning curve và giải thích xu hướng.

**Trả lời:**
- Dùng `plot_error_curve(errors, title, save_path)` trong `src/utils/plotting.py`: trục x là
  episode, trục y là sai số trung bình `|V_TD − V_MC|`, lưu tại `results/plots/td0_vs_mc_error.png`.
- Xu hướng mong đợi: những episode đầu sai số cao và dao động vì ước lượng còn sơ khai; càng về
  sau sai số giảm dần rồi ổn định quanh một mức thấp, phản ánh hai phương pháp hội tụ về cùng xấp
  xỉ `V^π`. Dao động nhỏ còn lại do policy random và tham số cố định.

## Câu 14
TD(0) có thể áp dụng trực tiếp cho action-value không?

**Trả lời:**
- Có — đó là **SARSA** (on-policy TD control):
  `Q(s,a) ← Q(s,a) + α[r + γQ(s',a') − Q(s,a)]` dùng hành động thực tế `a'`.
- Với off-policy one-step TD control cũng có **Q-learning** dùng `max_a' Q(s',a')`.
- Về bản chất, TD(0) dự đoán `V(s)`; mở rộng sang dự đoán `Q(s,a)` chỉ là thay bảng giá trị trạng
  thái bằng bảng giá trị hành động và thực hiện cùng công thức bootstrap một bước.

## Câu 15
Nếu reward rất thưa (sparse), TD(0) gặp vấn đề gì?

**Trả lời:**
- Khi hầu hết `r = 0`, TD error ban đầu gần 0 ở các trạng thái xa reward → `V` lan truyền rất
  chậm, cần rất nhiều episode mới thấy tín hiệu.
- Agent khó phân biệt hướng đi tốt vì mọi hành động đều có reward như nhau cho đến khi gặp đích.
- Khắc phục: tăng số episode/khám phá (`ε` cao hơn hoặc decay chậm hơn), dùng n-step return /
  Monte Carlo để lan truyền reward xa hơn, reward shaping, hoặc dùng Q-network cho state liên tục.
