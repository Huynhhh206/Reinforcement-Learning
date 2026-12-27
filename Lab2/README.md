# Lab 2: Q-learning và SARSA trên FrozenLake

Cài đặt và so sánh **Q-learning (off-policy)** với **SARSA (on-policy)** trên môi trường lưới `FrozenLake-v1`, đi từ Q-table, ε-greedy, đánh giá chính sách đến thực nghiệm so sánh khi môi trường trơn (`is_slippery=True`) và quét `epsilon_decay`.

> **Trạng thái:** Hai thuật toán chính đã cài đặt và chạy được tại `src/agents/q_learning.py` và `src/agents/sarsa.py`; tiện ích môi trường/vẽ biểu đồ ở `src/envs/frozenlake_setup.py`, `src/utils/plotting.py`. Các module khung trong `src/{policies,q_learning,sarsa,evaluate,experiments}.py`, `core/` và các test đang ở dạng TODO/skeleton (`NotImplementedError` / `pytest.skip("TODO")`).

---

## 1. Giới thiệu

FrozenLake là bài toán điều khiển rời rạc: agent xuất phát ở ô `S`, cố gắng đi tới ô đích `G` mà không rơi vào hố `H`. Bản đồ `4x4` có 16 trạng thái và 4 hành động (0 = trái, 1 = xuống, 2 = phải, 3 = lên). Khi `is_slippery=True`, hành động bị trượt theo xác suất nên môi trường có tính ngẫu nhiên.

Lab gồm 3 phase:

| Phase | Nội dung | Mục tiêu |
|---|---|---|
| 1 | Q-learning (off-policy) | Học Q-table bằng target `r + γ · max_a' Q(s', a')` |
| 2 | SARSA (on-policy) | Học Q-table bằng target `r + γ · Q(s', a')` với `a'` thực sự được chọn |
| 3 | So sánh Q-learning vs SARSA | So sánh công bằng theo seed, `is_slippery`, `epsilon_decay`; trả lời 5 câu hỏi |

Công thức cập nhật:

```
Q-learning: Q(s,a) ← Q(s,a) + α · [r + γ · max_a' Q(s',a') − Q(s,a)]
SARSA:      Q(s,a) ← Q(s,a) + α · [r + γ · Q(s',a')      − Q(s,a)]
ε-greedy:   ε xác suất chọn action ngẫu nhiên, ngược lại chọn argmax_a Q(s,a)
Giảm ε:     ε ← max(ε_min, ε · decay)   (sau mỗi episode)
```

Điểm khác cốt lõi: Q-learning dùng hành động **tốt nhất giả định** ở `s'` (off-policy), còn SARSA dùng hành động **thực tế sẽ đi tiếp** theo cùng chính sách ε-greedy (on-policy), nên SARSA thường thận trọng hơn gần vùng nguy hiểm.

---

## 2. Cấu trúc thư mục

```
Lab2/
├── config/
│   └── settings.py                 # Siêu tham số dùng chung
├── core/                           # Thư viện dùng chung (khung TODO)
│   ├── envs/env_factory.py         # make_frozenlake(is_slippery, map_name)
│   └── utils/
│       ├── metrics.py              # win_rate, stability, summarize
│       └── plotting.py             # plot_learning_curve, plot_comparison, plot_policy
├── src/
│   ├── agents/                     # Cài đặt chạy được
│   │   ├── q_learning.py           # train_q_learning + CLI
│   │   └── sarsa.py                # train_sarsa + CLI
│   ├── envs/frozenlake_setup.py    # Khám phá FrozenLake + CLI
│   ├── utils/plotting.py           # plot_learning_curve (matplotlib)
│   ├── policies.py                 # Khung: epsilon_greedy, decay_epsilon
│   ├── q_learning.py               # Khung: train_q_learning
│   ├── sarsa.py                    # Khung: train_sarsa
│   ├── evaluate.py                 # Khung: evaluate_policy
│   └── experiments.py              # Khung: run_comparison, run_epsilon_decay_sweep
├── notebooks/
│   ├── 01_qlearning.ipynb
│   ├── 02_sarsa.ipynb
│   └── 03_comparison.ipynb
├── phases/                         # Lý thuyết, thuật toán, Q&A từng phase
│   ├── phase1_qlearning/           #   theory.md, algorithm.md, qa.md
│   ├── phase2_sarsa/               #   theory.md, algorithm.md, qa.md
│   └── phase3_comparison/          #   theory.md, algorithm.md, qa.md
├── tests/                          # Khung test (pytest.skip TODO)
│   ├── test_env.py
│   ├── test_evaluate.py
│   ├── test_metrics.py
│   ├── test_policies.py
│   ├── test_q_learning.py
│   └── test_sarsa.py
├── results/
│   ├── data/                       # Q-table .npy, file kết quả
│   ├── plots/                      # Biểu đồ learning curve
│   ├── phase1_qlearning/
│   ├── phase2_sarsa/
│   └── phase3_comparison/
├── reports/
│   └── lab2_report.md              # Báo cáo tổng hợp
├── requirements.txt
└── README.md
```

---

## 3. Cài đặt

Yêu cầu: Python 3.9+ (khuyến nghị 3.10/3.11), `pip`.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

Các gói trong `requirements.txt`:

| Gói | Mục đích |
|---|---|
| `gymnasium` | Môi trường `FrozenLake-v1` |
| `numpy` | Q-table, random seed, xử lý mảng |
| `matplotlib` | Vẽ learning curve |
| `pandas` | Tổng hợp bảng so sánh |
| `jupyter` | Chạy notebooks |
| `pytest` | Chạy kiểm thử |

> Mọi lệnh bên dưới chạy từ thư mục gốc `Lab2/`.

---

## 4. Cách sử dụng

### 4.1. Khám phá môi trường

```bash
python -m src.envs.frozenlake_setup --is-slippery false --map-name 4x4
python -m src.envs.frozenlake_setup --is-slippery true
```

### 4.2. Huấn luyện Q-learning

```bash
python -m src.agents.q_learning --episodes 5000 --is-slippery false
python -m src.agents.q_learning --episodes 5000 --is-slippery true --epsilon-decay 0.999
```

### 4.3. Huấn luyện SARSA

```bash
python -m src.agents.sarsa --episodes 5000 --is-slippery false
python -m src.agents.sarsa --episodes 5000 --is-slippery true --epsilon-decay 0.999
```

Tham số dòng lệnh dùng chung cho cả hai thuật toán:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--episodes` | `5000` | Số episode huấn luyện |
| `--alpha` | `0.1` | Learning rate α |
| `--gamma` | `0.99` | Hệ số chiết khấu γ |
| `--epsilon-decay` | `0.999` | Hệ số suy giảm ε mỗi episode (ε_min = 0.01) |
| `--is-slippery` | `false` | Bật/tắt tính trơn của băng (`true`/`false`) |
| `--seed` | `42` | Seed cho reset môi trường và random action |

Tham số cố định trong script: `epsilon_start = 1.0`, `epsilon_min = 0.01`.

Đầu ra sau khi chạy:

- `results/data/q_learning_qtable.npy` / `results/data/sarsa_qtable.npy` — Q-table đã học.
- `results/plots/q_learning_curve.png` / `results/plots/sarsa_curve.png` — reward theo episode kèm trung bình trượt 100.
- In ra màn hình tỉ lệ thắng trung bình của 100 episode cuối.

> Thư mục `results/data/` và `results/plots/` phải tồn tại trước khi chạy (repo đã có sẵn qua `.gitkeep`).

### 4.4. Siêu tham số dùng chung

`config/settings.py`:

| Hằng số | Giá trị |
|---|---|
| `EPISODES` | `5000` |
| `ALPHA` | `0.1` |
| `GAMMA` | `0.99` |
| `EPSILON_START` | `1.0` |
| `EPSILON_MIN` | `0.01` |
| `EPSILON_DECAY` | `0.999` |
| `SEEDS` | `(0, 1, 2, 3, 4)` |

### 4.5. Notebooks

```bash
jupyter notebook notebooks/
```

Mở lần lượt `01_qlearning.ipynb` → `02_sarsa.ipynb` → `03_comparison.ipynb`.

### 4.6. Kiểm thử

```bash
pytest -v
```

### 4.7. Các module đang ở dạng khung

Các hàm sau đã có chữ ký nhưng chưa cài đặt (`NotImplementedError` / `pytest.skip("TODO")`):

- `src/policies.py`: `epsilon_greedy(q_table, state, epsilon, rng)`, `decay_epsilon(...)`
- `src/q_learning.py`: `train_q_learning(...)`
- `src/sarsa.py`: `train_sarsa(...)`
- `src/evaluate.py`: `evaluate_policy(q_table, episodes=100, is_slippery=False, seed=123)`
- `src/experiments.py`: `run_comparison(is_slippery, seeds)`, `run_epsilon_decay_sweep(decays=(0.99, 0.999, 0.9999))`
- `core/envs/env_factory.py`: `make_frozenlake(...)`
- `core/utils/metrics.py`: `win_rate`, `stability`, `summarize`
- `core/utils/plotting.py`: `plot_learning_curve`, `plot_comparison`, `plot_policy`

> Lưu ý: bản cài đặt chạy được hiện nằm ở `src/agents/`, không phải các file khung ở `src/`. Khi hoàn thiện khung, có thể giữ CLI trong `src/agents/` gọi lại các hàm dùng chung để tránh trùng lặp logic.

---

## 5. Nội dung 3 phase

Mỗi phase có tài liệu trong `phases/` gồm `theory.md` (lý thuyết), `algorithm.md` (các bước thuật toán) và `qa.md` (câu hỏi ôn tập kèm trả lời mẫu).

### Phase 1 — Q-learning (off-policy)
- Khởi tạo Q-table `|S| × |A|` toàn 0; mỗi episode chọn action theo ε-greedy, cập nhật Q theo `r + γ · max_a' Q(s', a')`, giảm ε sau mỗi episode.
- Code chạy được: `src/agents/q_learning.py`; tài liệu: `phases/phase1_qlearning/`, notebook `01_qlearning.ipynb`.

### Phase 2 — SARSA (on-policy)
- Chọn trước `a` ở đầu episode; sau mỗi bước chọn `a'` từ `s'` theo ε-greedy **trước khi cập nhật**, dùng target `r + γ · Q(s', a')`, rồi chuyển `(s, a) ← (s', a')`.
- Code chạy được: `src/agents/sarsa.py`; tài liệu: `phases/phase2_sarsa/`, notebook `02_sarsa.ipynb`.

### Phase 3 — So sánh Q-learning vs SARSA
- Train cả hai cùng seed/tham số, vẽ learning curve chung trên một biểu đồ; lặp lại với `is_slippery=True`; quét `epsilon_decay` (0.99, 0.999, 0.9999); tổng hợp reward trung bình, tỉ lệ thắng, độ lệch chuẩn.
- Trả lời 5 câu hỏi bắt buộc trong `phases/phase3_comparison/qa.md`; notebook `03_comparison.ipynb`.

---

## 6. Kiểm thử

Các file test trong `tests/` hiện là khung với `pytest.skip("TODO")`:

| File | Test dự kiến | Nội dung kiểm tra |
|---|---|---|
| `tests/test_env.py` | `test_frozenlake_4x4_has_16_states` | `FrozenLake-v1` bản 4x4 có 16 trạng thái |
| `tests/test_policies.py` | `test_epsilon_one_explores` | `ε = 1` luôn chọn action ngẫu nhiên |
| | `test_ties_are_broken_randomly` | Các action đồng điểm được chọn ngẫu nhiên, không luôn là 0 |
| `tests/test_q_learning.py` | `test_q_table_shape` | Q-table có shape `(n_states, n_actions)` |
| | `test_rewards_length` | Độ dài `rewards_per_episode == episodes` |
| `tests/test_sarsa.py` | `test_q_table_shape` | Q-table có shape `(n_states, n_actions)` |
| | `test_next_action_is_reused` | `a'` đã chọn được dùng cho cập nhật và vòng lặp kế tiếp |
| `tests/test_evaluate.py` | `test_evaluation_does_not_change_q_table` | Đánh giá greedy không sửa Q-table |
| `tests/test_metrics.py` | `test_win_rate_range` | `win_rate` nằm trong `[0, 1]` |

Chạy:

```bash
pytest -v
```

---

## 7. Kết quả, báo cáo và tài liệu tham khảo

### Kết quả
- Q-table và biểu đồ từ CLI được lưu trong `results/data/` và `results/plots/`.
- Kết quả theo từng phase nằm trong `results/phase1_qlearning/`, `results/phase2_sarsa/`, `results/phase3_comparison/`.

### Báo cáo
- Báo cáo tổng hợp: `reports/lab2_report.md` (6 mục: bài toán, Q-learning, SARSA, so sánh, trả lời 5 câu hỏi, kết luận).
- Tài liệu từng phase: `phases/phaseX_*/theory.md`, `algorithm.md`, `qa.md`.

### Tài liệu tham khảo
- Sutton & Barto (2018), *Reinforcement Learning: An Introduction* (2nd ed.), Ch. 5–6, MIT Press.
- [Gymnasium — FrozenLake](https://gymnasium.farama.org/environments/toy_text/frozen_lake/)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
