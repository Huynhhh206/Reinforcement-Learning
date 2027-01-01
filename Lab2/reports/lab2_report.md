# Báo cáo Lab 2: Q-learning và SARSA trên FrozenLake

## 1. Bài toán và môi trường

### 1.1. Bài toán

Lab cài đặt và so sánh hai thuật toán học tăng cường dạng TD (Temporal-Difference) trên môi trường lưới `FrozenLake-v1`:

- **Q-learning** (off-policy TD control): học giá trị hành động tối ưu bằng target `r + γ · max_a' Q(s', a')`.
- **SARSA** (on-policy TD control): học giá trị của chính sách đang chạy bằng target `r + γ · Q(s', a')`, với `a'` được chọn theo ε-greedy trước khi cập nhật.

Mục tiêu: đi từ ô xuất phát `S` tới ô đích `G` mà không rơi vào hố `H`.

### 1.2. Môi trường FrozenLake 4x4

- Bản đồ `4x4`: 16 trạng thái, 4 hành động (`0 = trái`, `1 = xuống`, `2 = phải`, `3 = lên`).
- Phần thưởng thưa: `+1` khi tới `G`, `0` ở các bước khác (kể cả khi rơi xuống `H`).
- Episode kết thúc khi tới `G`, rơi xuống `H`, hoặc bị cắt do giới hạn bước (`truncated`).
- `is_slippery=False`: môi trường xác định, hành động được thực hiện chính xác.
- `is_slippery=True`: hành động bị trượt theo xác suất, môi trường có tính ngẫu nhiên.

### 1.3. Siêu tham số và thiết lập thực nghiệm

| Tham số | Giá trị |
|---|---|
| `episodes` | 5000 |
| `alpha` (α) | 0.1 |
| `gamma` (γ) | 0.99 |
| `epsilon_start` | 1.0 |
| `epsilon_min` | 0.01 |
| `epsilon_decay` | 0.999 (mặc định) |
| `SEEDS` | `(0, 1, 2, 3, 4)` |
| Seed cho phase 1/2 | 42 |
| Số episode đánh giá greedy | 1000 (seed 123) |

Công thức cập nhật chung:

```
Q-learning: Q(s,a) ← Q(s,a) + α · [r + γ · max_a' Q(s',a') − Q(s,a)]
SARSA:      Q(s,a) ← Q(s,a) + α · [r + γ · Q(s',a')      − Q(s,a)]
ε-greedy:   với xác suất ε chọn hành động ngẫu nhiên, ngược lại chọn argmax Q(s,a)
Giảm ε:     ε ← max(ε_min, ε · decay) sau mỗi episode
```

Q-table khởi tạo toàn 0; khi nhiều hành động đồng điểm, chọn ngẫu nhiên trong các hành động tốt nhất.

---

## 2. Q-learning: cài đặt và kết quả

### 2.1. Cài đặt

- File: `src/agents/q_learning.py` — hàm `train_q_learning(...)` và CLI.
- Chính sách ε-greedy và suy giảm ε: `src/policies.py`.
- Môi trường: `core/envs/env_factory.py`.
- Đặc điểm cài đặt:
  - Mỗi bước chọn `a` theo ε-greedy từ Q-table.
  - Target dùng `max_a' Q(s', a')`; nếu `terminated` thì target `= r` (không bootstrap), nếu `truncated` thì vẫn bootstrap.
  - Sau mỗi episode cập nhật `ε = max(ε_min, ε · decay)`.

### 2.2. Kết quả train (seed = 42, 5000 episode)

| Môi trường | Win rate 100 episode cuối | Mean reward 100 episode cuối | Std (100 cuối) | Eval win rate (1000 ep) | Eval mean reward | Eval mean steps |
|---|---:|---:|---:|---:|---:|---:|
| `is_slippery=False` | 0.99 | 0.99 | 0.0995 | 1.00 | 1.00 | 6.00 |
| `is_slippery=True` | 0.63 | 0.63 | 0.4828 | 0.746 | 0.746 | 44.72 |

Nhận xét:

- Khi `is_slippery=False`, Q-learning học đường đi tối ưu 6 bước và đạt tỉ lệ thắng 100% khi đánh giá greedy.
- Khi `is_slippery=True`, môi trường ngẫu nhiên nên tỉ lệ thắng và độ ổn định thấp hơn rõ rệt; agent cần nhiều bước hơn để tới đích.

Minh họa learning curve:

- `results/phase1_qlearning/learning_curve_deterministic.png`
- `results/phase1_qlearning/learning_curve_slippery.png`

Q-table và metrics được lưu tại:

- `results/phase1_qlearning/q_learning_qtable_deterministic.npy`
- `results/phase1_qlearning/q_learning_qtable_slippery.npy`
- `results/phase1_qlearning/metrics_deterministic.json`
- `results/phase1_qlearning/metrics_slippery.json`

---

## 3. SARSA: cài đặt và kết quả

### 3.1. Cài đặt

- File: `src/agents/sarsa.py` — hàm `train_sarsa(...)` và CLI.
- Các điểm cài đặt on-policy:
  - Chọn `a` theo ε-greedy ngay đầu mỗi episode.
  - Sau mỗi bước, chọn `a'` từ `s'` theo ε-greedy **trước khi cập nhật**.
  - Target là `r + γ · Q(s', a')`; nếu `terminated` thì target `= r` (không bootstrap).
  - Tái sử dụng `a'` đã chọn làm hành động cho bước kế tiếp (`s ← s'`, `a ← a'`).
  - Giảm ε sau mỗi episode: `ε ← max(ε_min, ε · decay)`.

### 3.2. Kết quả train (seed = 42, 5000 episode)

| Môi trường | Win rate 100 episode cuối | Mean reward 100 episode cuối | Std (100 cuối) | Eval win rate (1000 ep) | Eval mean reward | Eval mean steps |
|---|---:|---:|---:|---:|---:|---:|
| `is_slippery=False` | 0.99 | 0.99 | 0.0995 | 1.00 | 1.00 | 6.00 |
| `is_slippery=True` | 0.66 | 0.66 | 0.4737 | 0.726 | 0.726 | 40.70 |

Nhận xét:

- Ở môi trường xác định, SARSA cũng hội tụ tới đường đi tối ưu 6 bước, kết quả tương đương Q-learning.
- Ở môi trường trơn, SARSA đạt win rate train nhỉnh hơn Q-learning trên seed 42 (0.66 so với 0.63) và số bước trung bình khi đánh giá thấp hơn (40.70 so với 44.72).

Minh họa learning curve:

- `results/phase2_sarsa/learning_curve_deterministic.png`
- `results/phase2_sarsa/learning_curve_slippery.png`

Q-table và metrics:

- `results/phase2_sarsa/sarsa_qtable_deterministic.npy`
- `results/phase2_sarsa/sarsa_qtable_slippery.npy`
- `results/phase2_sarsa/metrics_deterministic.json`
- `results/phase2_sarsa/metrics_slippery.json`

---

## 4. So sánh Q-learning và SARSA

### 4.1. Phương pháp so sánh

- Train cả hai thuật toán với cùng tham số, cùng `episodes=5000`, cùng `epsilon_decay=0.999`, cùng 5 seed `(0, 1, 2, 3, 4)`.
- Lặp lại cho cả `is_slippery=False` và `is_slippery=True`.
- Với mỗi seed, ghi nhận:
  - Win rate / mean reward / độ lệch chuẩn của 100 episode cuối khi train.
  - Win rate / mean reward / mean steps khi đánh giá greedy 1000 episode (seed 123).
  - Tốc độ hội tụ: episode đầu tiên mà trung bình trượt 100 episode đạt `>= 0.7`.
- Tổng hợp trung bình ± độ lệch chuẩn qua 5 seed.

Mã thực nghiệm: `src/experiments.py` (`run_comparison`, `run_epsilon_decay_sweep`).

Kết quả chi tiết:

- `results/phase3_comparison/comparison_per_seed.csv`
- `results/phase3_comparison/comparison_summary.csv`
- `results/phase3_comparison/slippery_true/comparison_per_seed.csv`
- `results/phase3_comparison/slippery_true/comparison_summary.csv`

### 4.2. Kết quả `is_slippery=False` (trung bình 5 seed)

| Thuật toán | Train win rate | Train mean reward | Train stability (std) | Eval win rate | Eval mean steps | Convergence episode (mean ± std) |
|---|---:|---:|---:|---:|---:|---:|
| Q-learning | 0.994 ± 0.005 | 0.994 | 0.0597 | 1.000 ± 0.000 | 6.00 ± 0.00 | 1260.8 ± 83.7 |
| SARSA | 0.992 ± 0.004 | 0.992 | 0.0796 | 1.000 ± 0.000 | 6.00 ± 0.00 | 1221.4 ± 129.0 |

Nhận xét:

- Ở môi trường xác định, hai thuật toán gần như tương đương: đều đạt eval win rate 100%, cùng đường đi tối ưu 6 bước.
- Chênh lệch train win rate rất nhỏ (0.994 so với 0.992); khác biệt chủ yếu nằm ở dao động giữa các seed.

### 4.3. Kết quả `is_slippery=True` (trung bình 5 seed)

| Thuật toán | Train win rate | Train mean reward | Train stability (std) | Eval win rate | Eval mean steps | Convergence episode (mean ± std) |
|---|---:|---:|---:|---:|---:|---:|
| Q-learning | 0.606 ± 0.047 | 0.606 | 0.4867 | 0.7334 ± 0.0094 | 42.27 ± 2.06 | 3980.4 ± 183.2 |
| SARSA | 0.628 ± 0.028 | 0.628 | 0.4826 | 0.7278 ± 0.0020 | 40.94 ± 0.33 | 4155.6 ± 161.7 |

Nhận xét:

- Trong môi trường trơn, kết quả của cả hai thuật toán đều giảm so với môi trường xác định, phản ánh độ khó của bài toán ngẫu nhiên.
- SARSA đạt train win rate trung bình cao hơn (0.628 so với 0.606), độ lệch chuẩn giữa các seed nhỏ hơn (0.028 so với 0.047), eval mean steps thấp hơn (40.94 so với 42.27) và độ ổn định eval cao hơn (std mean steps 0.33 so với 2.06).
- Q-learning lại nhỉnh hơn nhẹ ở eval win rate greedy (0.7334 so với 0.7278), nhưng chênh lệch chỉ khoảng 0.6 điểm phần trăm và có thể do ngẫu nhiên/seed.
- Như vậy trên FrozenLake 4x4, ưu thế "an toàn hơn" của SARSA **không thể hiện rõ rệt**; số liệu cho thấy SARSA ổn định hơn đôi chút khi train còn Q-learning tối ưu greedy nhỉnh hơn rất nhẹ. Điều này phù hợp với nhận định trong `phases/phase3_comparison/theory.md`: khác biệt trên lưới 4x4 có thể nhỏ và cần kết luận dựa trên nhiều seed.

Biểu đồ so sánh chung (trung bình 5 seed, trung bình trượt 100):

![So sánh Q-learning và SARSA - is_slippery=False](../results/phase3_comparison/comparison_deterministic.png)

![So sánh Q-learning và SARSA - is_slippery=True](../results/phase3_comparison/comparison_slippery.png)

### 4.4. Quét `epsilon_decay`

Thiết lập: seed = 42, 5000 episode, `epsilon_decay ∈ {0.99, 0.999, 0.9999}`, chạy cho cả Q-learning và SARSA, ở cả hai chế độ môi trường. Chỉ số dưới đây là 100 episode cuối khi train.

**`is_slippery=False`:**

| Thuật toán | `epsilon_decay` | Win rate 100 cuối | Mean reward 100 cuối | Std (100 cuối) |
|---|---:|---:|---:|---:|
| Q-learning | 0.99 | 1.00 | 1.00 | 0.0000 |
| Q-learning | 0.999 | 0.99 | 0.99 | 0.0995 |
| Q-learning | 0.9999 | 0.26 | 0.26 | 0.4386 |
| SARSA | 0.99 | 1.00 | 1.00 | 0.0000 |
| SARSA | 0.999 | 0.99 | 0.99 | 0.0995 |
| SARSA | 0.9999 | 0.23 | 0.23 | 0.4208 |

**`is_slippery=True`:**

| Thuật toán | `epsilon_decay` | Win rate 100 cuối | Mean reward 100 cuối | Std (100 cuối) |
|---|---:|---:|---:|---:|
| Q-learning | 0.99 | 0.22 | 0.22 | 0.4142 |
| Q-learning | 0.999 | 0.63 | 0.63 | 0.4828 |
| Q-learning | 0.9999 | 0.01 | 0.01 | 0.0995 |
| SARSA | 0.99 | 0.52 | 0.52 | 0.4996 |
| SARSA | 0.999 | 0.66 | 0.66 | 0.4737 |
| SARSA | 0.9999 | 0.05 | 0.05 | 0.2179 |

Nhận xét:

- Ở môi trường xác định, `decay=0.99` và `0.999` đều hội tụ tốt; `0.99` thậm chí đạt 1.00 ở 100 episode cuối vì ε giảm nhanh về `ε_min` và agent khai thác chính sách đã học sớm.
- Ở môi trường trơn, `decay=0.999` cho kết quả tốt nhất với cả hai thuật toán (Q-learning 0.63, SARSA 0.66). `decay=0.99` giảm ε quá nhanh nên khám phá chưa đủ, kết quả thấp hơn (0.22 và 0.52).
- `decay=0.9999` cần thời gian dài hơn nhiều để giảm ε: sau 5000 episode, `ε ≈ 0.9999^5000 ≈ 0.61`, agent vẫn còn khám phá rất nhiều nên win rate 100 episode cuối còn thấp (0.26/0.23 ở không trơn, 0.01/0.05 ở trơn). Đây là hiệu ứng "chưa đủ thời gian hội tụ" chứ không khẳng định decay lớn luôn kém; nếu tăng số episode, kết quả sẽ cải thiện.
- SARSA có vẻ chịu ảnh hưởng ít hơn Q-learning khi `decay=0.99` trong môi trường trơn (0.52 so với 0.22), nhưng đây chỉ là một seed nên chỉ mang tính tham khảo.

Biểu đồ:

- `results/phase3_comparison/epsilon_decay/epsilon_decay_q_learning_deterministic.png`
- `results/phase3_comparison/epsilon_decay/epsilon_decay_sarsa_deterministic.png`
- `results/phase3_comparison/epsilon_decay/epsilon_decay_both_deterministic.png`
- `results/phase3_comparison/epsilon_decay/epsilon_decay_q_learning_slippery.png`
- `results/phase3_comparison/epsilon_decay/epsilon_decay_sarsa_slippery.png`
- `results/phase3_comparison/epsilon_decay/epsilon_decay_both_slippery.png`
- Bảng số liệu: `results/phase3_comparison/epsilon_decay/epsilon_decay_summary.csv`

---

## 5. Trả lời 5 câu hỏi

### Câu 1. Trình bày nguyên lý hoạt động của Q-learning. Vì sao Q-learning được gọi là off-policy?

- Q-learning duy trì Q-table kích thước `|S| × |A|`, khởi tạo 0. Mỗi episode, agent chọn hành động theo ε-greedy, thực hiện bước môi trường nhận `(r, s')`, rồi cập nhật:
  `Q(s,a) ← Q(s,a) + α · [r + γ · max_a' Q(s',a') − Q(s,a)]`.
  Nếu `s'` là trạng thái kết thúc (`terminated`), target `= r`. Sau mỗi episode giảm ε.
- Q-learning là **off-policy** vì target dùng `max_a' Q(s',a')` — giá trị của hành động tốt nhất giả định ở `s'` — chứ không phải giá trị của hành động thực tế mà agent sẽ chọn theo chính sách ε-greedy. Chính sách hành vi (behavior policy, ε-greedy) tách rời chính sách đích (target policy, greedy tối ưu), nên agent có thể học chính sách tối ưu trong khi vẫn đang khám phá.
- Kết quả thực nghiệm: ở `is_slippery=False`, Q-learning đạt eval win rate 1.00, 6 bước; ở `is_slippery=True`, eval win rate 0.7334 ± 0.0094, 42.27 bước (trung bình 5 seed).

### Câu 2. So sánh công thức cập nhật Q-value của Q-learning và SARSA. Sự khác biệt ảnh hưởng thế nào đến chiến lược học?

- Q-learning: `Q(s,a) ← Q(s,a) + α · [r + γ · max_a' Q(s',a') − Q(s,a)]`.
- SARSA: `Q(s,a) ← Q(s,a) + α · [r + γ · Q(s',a') − Q(s,a)]`, với `a'` được chọn theo ε-greedy ngay sau khi quan sát `s'` và trước khi cập nhật, rồi được tái sử dụng ở bước kế tiếp.
- Q-learning luôn đánh giá theo hành động tốt nhất giả định → học hướng tới chính sách tham lam tối ưu, có thể chọn đường đi tối ưu nhưng sát nguy hiểm hơn.
- SARSA đánh giá theo đúng hành động agent thực sự sẽ đi tiếp, kể cả khi hành động đó là ngẫu nhiên do ε → ước lượng giá trị của chính sách ε-greedy đang chạy, thường được kỳ vọng thận trọng hơn gần hố.
- Số liệu thực tế trên FrozenLake 4x4:
  - `is_slippery=False`: gần như tương đương (train win 0.994 so với 0.992; eval cùng 1.00, 6 bước).
  - `is_slippery=True`: SARSA có train win rate cao hơn và ổn định hơn giữa các seed (0.628 ± 0.028 so với 0.606 ± 0.047), số bước eval thấp hơn (40.94 so với 42.27); Q-learning nhỉnh hơn rất nhẹ ở eval win rate greedy (0.7334 so với 0.7278).
  - Kết luận: khác biệt lý thuyết là rõ, nhưng trên lưới 4x4 đơn giản thực nghiệm chỉ cho thấy SARSA ổn định hơn đôi chút, chưa đủ để khẳng định vượt trội rõ rệt.

### Câu 3. Giải thích vai trò của chính sách ε-greedy trong hai thuật toán. Nếu ε quá lớn hoặc quá nhỏ thì sao?

- ε-greedy cân bằng khám phá (exploration) và khai thác (exploitation): với xác suất `ε` chọn hành động ngẫu nhiên, với xác suất `1−ε` chọn hành động có Q lớn nhất (đồng điểm thì chọn ngẫu nhiên). Trong cả hai thuật toán, ε-greedy là chính sách hành vi; SARSA dùng luôn hành động được chọn bởi chính sách này để tính target, còn Q-learning dùng `max` (bỏ qua phần ngẫu nhiên).
- Nếu `ε` quá lớn (hoặc giảm quá chậm): agent khám phá quá nhiều, hành vi gần như ngẫu nhiên, hội tụ chậm, learning curve dao động mạnh và không tận dụng được Q-table đã học.
- Nếu `ε` quá nhỏ (hoặc giảm quá nhanh): agent khai thác sớm các giá trị chưa đủ tốt, dễ kẹt ở đường đi cục bộ; ở SARSA, `ε` nhỏ cũng làm mất tính thận trọng đặc trưng.
- Kết quả quét `epsilon_decay` phù hợp:
  - `decay=0.999` là cân bằng tốt nhất trong thí nghiệm (ở môi trường trơn: Q-learning 0.63, SARSA 0.66).
  - `decay=0.99` giảm ε quá nhanh: ở môi trường trơn chỉ đạt 0.22 (Q-learning) và 0.52 (SARSA).
  - `decay=0.9999` giảm quá chậm: sau 5000 episode ε vẫn ≈ 0.61 nên win rate cuối rất thấp (0.01–0.05 ở môi trường trơn); cần nhiều episode hơn để hội tụ.

### Câu 4. Trong môi trường rủi ro cao, Q-learning hay SARSA học an toàn hơn? Vì sao?

- Về lý thuyết, **SARSA** thường học chính sách an toàn hơn trong môi trường rủi ro.
- Lý do: SARSA tính target bằng `Q(s', a')` với `a'` được chọn theo ε-greedy, nên nó tính cả khả năng hành động khám phá ngẫu nhiên dẫn tới trạng thái nguy hiểm. Những đường đi sát hố bị giảm giá trị vì "bị phạt" khi `a'` ngẫu nhiên rơi xuống hố. Q-learning dùng `max Q(s', ·)`, luôn giả định sẽ chọn hành động tốt nhất ở `s'`, không tính rủi ro khám phá, nên có thể chọn đường đi tối ưu sát mép nguy hiểm hơn.
- Kết quả thực nghiệm (`is_slippery=True`, trung bình 5 seed): SARSA đạt train win rate 0.628 ± 0.028 (Q-learning 0.606 ± 0.047), std nhỏ hơn và mean steps khi eval thấp hơn (40.94 so với 42.27), cho thấy SARSA ổn định/thận trọng hơn đôi chút. Tuy nhiên eval win rate greedy của Q-learning lại nhỉnh hơn nhẹ (0.7334 so với 0.7278). Trên FrozenLake 4x4, khác biệt không lớn; cần môi trường rủi ro rõ hơn (ví dụ 8x8 hoặc phạt rơi hố) để thấy rõ ưu thế an toàn của SARSA.

### Câu 5. Nếu đồ thị tổng reward theo episode dao động mạnh hoặc không tăng, nêu 3 nguyên nhân và cách khắc phục.

**Dao động mạnh:**

1. `α` quá lớn → cập nhật Q nhảy mạnh. Khắc phục: giảm `α` (ví dụ 0.05–0.1) hoặc dùng learning rate giảm dần.
2. `ε` còn lớn/giảm quá chậm, hoặc môi trường `is_slippery=True` có ngẫu nhiên cao. Khắc phục: chọn `epsilon_decay` phù hợp (0.999 trong thí nghiệm), tăng số episode, đánh giá bằng trung bình trượt 100 thay vì từng episode, chạy nhiều seed và lấy trung bình.
3. Q-table chưa đủ mẫu cho một số trạng thái (reward thưa, ít tới đích). Khắc phục: tăng số episode, tăng `ε` ban đầu hoặc giảm tốc độ giảm `ε`, kiểm tra tie-breaking/chính sách thăm dò.

**Không tăng theo thời gian:**

1. `ε` giảm quá nhanh hoặc chính sách kẹt ở cực tiểu cục bộ (ví dụ argmax luôn chọn một hướng). Khắc phục: tăng `epsilon_decay` (0.999–0.9999) hoặc chọn bộ tham số cân bằng, phá đồng điểm ngẫu nhiên khi Q bằng nhau.
2. `γ` quá nhỏ làm agent không lan truyền được reward ở cuối episode về đầu. Khắc phục: tăng `γ` gần 1 (0.99).
3. Lỗi cài đặt: cập nhật sai target (quên bootstrap hoặc không xử lý trạng thái kết thúc), không chọn đủ hành động, hoặc đánh giá sai. Khắc phục: kiểm tra công thức, viết test, so sánh với `is_slippery=False` để debug.
4. Cách khắc phục chung: quét tham số có kiểm soát (một biến mỗi lần), so sánh trên nhiều seed và đọc biểu đồ trung bình trượt.

---

## 6. Kết luận

- Đã cài đặt và chạy được cả **Q-learning** (`src/agents/q_learning.py`) và **SARSA** (`src/agents/sarsa.py`) trên `FrozenLake-v1`, với ε-greedy, suy giảm ε, đánh giá greedy và lưu kết quả.
- Ở môi trường xác định (`is_slippery=False`), cả hai thuật toán đều hội tụ tốt, đạt eval win rate 100% với đường đi tối ưu 6 bước; khác biệt giữa chúng không đáng kể.
- Ở môi trường trơn (`is_slippery=True`), kết quả thấp hơn và dao động mạnh hơn. Trung bình 5 seed, SARSA có train win rate cao hơn và ổn định hơn giữa các seed (0.628 ± 0.028 so với 0.606 ± 0.047), số bước eval thấp hơn; Q-learning nhỉnh hơn rất nhẹ ở eval win rate greedy (0.7334 so với 0.7278). Vì vậy trên lưới 4x4, ưu thế "an toàn hơn" của SARSA chỉ thể hiện nhẹ, không thật sự nổi bật.
- `epsilon_decay=0.999` cho kết quả cân bằng tốt nhất trong khoảng thử nghiệm; `0.99` giảm ε quá nhanh còn `0.9999` cần nhiều episode hơn 5000 để hội tụ.
- Hạn chế: kết quả phụ thuộc seed và số episode; với `decay=0.9999`, cần tăng `episodes` (ví dụ 20000–50000) để đánh giá đầy đủ. Ngoài ra nên mở rộng thí nghiệm sang bản đồ 8x8 hoặc thêm phạt rơi hố để làm rõ khác biệt an toàn giữa SARSA và Q-learning.
- Toàn bộ số liệu, biểu đồ và mã thực nghiệm được lưu tại `results/phase1_qlearning/`, `results/phase2_sarsa/`, `results/phase3_comparison/` và `src/experiments.py`.
