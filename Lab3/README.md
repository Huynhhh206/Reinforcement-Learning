# Lab 3: TD(0), n-step Q-learning và Function Approximation

Cài đặt và so sánh **TD(0) với Monte Carlo**, **n-step Q-learning** và **xấp xỉ Q-function bằng mạng nơ-ron** trên `CartPole-v1`, đi từ rời rạc hoá trạng thái liên tục đến huấn luyện Q-network và tổng hợp kết quả.

> **Trạng thái:** Các script chính đã cài đặt và chạy được tại `src/td_learning/td0.py`, `src/nstep/nstep_qlearning.py`, `src/function_approximation/q_network.py`, `src/function_approximation/train_qnetwork.py`, cùng tiện ích `src/utils/{discretization,plotting}.py`. Các module khung trong `src/{td0,monte_carlo,nstep_qlearning,q_function_approximation}.py`, `core/` và các test đang ở dạng TODO/skeleton (`NotImplementedError` / `pytest.skip("TODO")`).

---

## 1. Giới thiệu

Lab gồm 4 phase:

| Phase | Nội dung | Mục tiêu |
|---|---|---|
| 1 | TD(0) và Monte Carlo | Prediction dưới policy cố định trên state CartPole đã rời rạc hoá; so sánh sai số hội tụ |
| 2 | n-step Q-learning | Dùng n reward thật rồi bootstrap bằng `max Q`, so sánh `n = 1, 3, 5` |
| 3 | Q-function Approximation | Thay Q-table bằng mạng `Q_θ(s,a)` (4 → ẩn ReLU → 2) huấn luyện trực tuyến |
| 4 | So sánh tổng hợp | Gom kết quả phase 1–3, lập bảng và kết luận |

Công thức chính:

```
TD(0):         V(s) ← V(s) + α · [r + γ · V(s') − V(s)]
Monte Carlo:   V(s) ← V(s) + α · [G − V(s)]            (first-visit, sau episode)
n-step return: G_t^(n) = Σ_{i=0}^{n-1} γ^i r_{t+i} + γ^n · max_a Q(s_{t+n}, a)
Q-network:     loss = (r + γ · max_a' Q_θ(s',a') − Q_θ(s,a))²   (0 bootstrap nếu done)
```

Môi trường: `CartPole-v1` (state 4 chiều liên tục, 2 hành động). Vì state liên tục, Phase 1–2 rời rạc hoá bằng `src/utils/discretization.py` với `BINS = (6, 6, 6, 6)` (tối đa `6^4 = 1296` bin) và biên `BOUNDS`:

| Chiều | Ý nghĩa | Biên |
|---|---|---|
| 0 | Vị trí xe | `(-2.4, 2.4)` |
| 1 | Vận tốc xe | `(-3.0, 3.0)` (clip) |
| 2 | Góc sào | `(-0.209, 0.209)` |
| 3 | Vận tốc góc sào | `(-3.5, 3.5)` (clip) |

Phase 3 dùng trực tiếp state liên tục làm input mạng, không cần rời rạc hoá.

---

## 2. Cấu trúc thư mục

```
Lab3/
├── config/
│   └── settings.py                       # EPISODES, ALPHA, GAMMA, N_VALUES, SEEDS
├── core/                                 # Thư viện dùng chung (khung TODO)
│   ├── discretization/state_discretizer.py
│   ├── envs/env_factory.py               # make_cartpole
│   ├── memory/replay_buffer.py           # ReplayBuffer (khung)
│   ├── networks/q_network.py             # QNetwork (khung)
│   └── utils/{metrics,plotting}.py
├── src/
│   ├── td_learning/td0.py                # TD(0) vs Monte Carlo + CLI
│   ├── nstep/nstep_qlearning.py          # n-step Q-learning + CLI
│   ├── function_approximation/
│   │   ├── q_network.py                  # QNetwork (4 → 64 → 64 → 2) + demo forward
│   │   └── train_qnetwork.py             # Huấn luyện Q-network + CLI
│   ├── utils/
│   │   ├── discretization.py             # discretize(state, bins, bounds)
│   │   └── plotting.py                   # plot_learning_curve, plot_error_curve
│   ├── td0.py                            # Khung: td0_update, td0_prediction
│   ├── monte_carlo.py                    # Khung: monte_carlo_prediction
│   ├── nstep_qlearning.py                # Khung: n_step_return, train_nstep
│   └── q_function_approximation.py       # Khung: train_q_network
├── notebooks/
│   ├── 01_td0.ipynb
│   ├── 02_nstep.ipynb
│   ├── 03_function_approximation.ipynb
│   └── 04_comparison.ipynb
├── phases/                               # Lý thuyết, thuật toán, Q&A từng phase
│   ├── phase1_td0/                       #   theory.md, algorithm.md, qa.md
│   ├── phase2_nstep/
│   ├── phase3_function_approximation/
│   └── phase4_comparison/
├── tests/                                # Khung test (pytest.skip TODO)
│   ├── test_discretizer.py
│   ├── test_nstep.py
│   ├── test_q_network.py
│   └── test_td0.py
├── results/
│   ├── data/
│   ├── plots/
│   ├── phase1_td0/
│   ├── phase2_nstep/
│   ├── phase3_function_approximation/
│   └── phase4_comparison/
├── reports/
│   └── report.md                         # Báo cáo tổng hợp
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
| `gymnasium` | Môi trường `CartPole-v1` |
| `numpy` | Tính toán mảng, random seed, rời rạc hoá |
| `matplotlib` | Vẽ learning curve, error curve, loss curve |
| `torch` | Xây dựng và huấn luyện Q-network |
| `jupyter` | Chạy notebooks |
| `pytest` | Chạy kiểm thử |

> Mọi lệnh bên dưới chạy từ thư mục gốc `Lab3/`. PyTorch tự động dùng CUDA nếu có, ngược lại dùng CPU.

---

## 4. Cách sử dụng

### 4.1. Phase 1 — TD(0) và Monte Carlo

```bash
python -m src.td_learning.td0 --episodes 500 --alpha 0.1 --gamma 0.99 --seed 42
```

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--episodes` | `500` | Số episode chạy |
| `--alpha` | `0.1` | Learning rate α |
| `--gamma` | `0.99` | Hệ số chiết khấu γ |
| `--seed` | `42` | Seed |

Đầu ra: `results/plots/td0_vs_mc_error.png` (sai số `|V_TD − V_MC|` trung bình theo episode), in số state đã học và sai số trung bình 50 episode cuối. Script dùng chung một policy random cố định cho cả TD(0) và Monte Carlo, state được rời rạc hoá bằng `discretize`.

### 4.2. Phase 2 — n-step Q-learning

```bash
python -m src.nstep.nstep_qlearning --n-step 3 --episodes 500
python -m src.nstep.nstep_qlearning --n-step 1 --episodes 500
python -m src.nstep.nstep_qlearning --n-step 5 --episodes 500
```

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--n-step` | `3` | Số bước rollout `n` |
| `--episodes` | `500` | Số episode |
| `--alpha` | `0.1` | Learning rate α |
| `--gamma` | `0.99` | Hệ số chiết khấu γ |
| `--epsilon-decay` | `0.995` | Suy giảm ε sau mỗi episode (ε_start = 1.0, ε_min = 0.01) |
| `--seed` | `42` | Seed |

Đầu ra: `results/plots/nstep{n}_curve.png`, in reward trung bình 50 episode cuối. Cài đặt theo chỉ số `τ` và `T` (Sutton & Barto, Ch. 7) để xử lý các bước cuối episode chưa đủ `n` bước.

### 4.3. Phase 3 — Q-function Approximation

```bash
# Kiểm tra forward pass của mạng
python -m src.function_approximation.q_network

# Huấn luyện Q-network trực tuyến trên CartPole
python -m src.function_approximation.train_qnetwork --episodes 300 --lr 1e-3 --seed 42
```

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--episodes` | `300` | Số episode huấn luyện |
| `--gamma` | `0.99` | Hệ số chiết khấu γ |
| `--lr` | `1e-3` | Learning rate của Adam |
| `--seed` | `42` | Seed |

Mạng `QNetwork(state_dim=4, n_actions=2, hidden_dim=64)`: `Linear(4→64) → ReLU → Linear(64→64) → ReLU → Linear(64→2)`. Huấn luyện trực tuyến từng transition, **chưa dùng replay buffer và target network** (hai kỹ thuật này thuộc Lab 4).

Đầu ra: `results/plots/qnetwork_reward.png`, `results/plots/qnetwork_loss.png`, in reward trung bình 50 episode cuối.

### 4.4. Siêu tham số dùng chung

`config/settings.py`:

| Hằng số | Giá trị |
|---|---|
| `EPISODES` | `500` |
| `ALPHA` | `0.1` |
| `GAMMA` | `0.99` |
| `N_VALUES` | `(1, 3, 5)` |
| `SEEDS` | `(0, 1, 2)` |

### 4.5. Notebooks

```bash
jupyter notebook notebooks/
```

Mở lần lượt `01_td0.ipynb` → `04_comparison.ipynb`.

### 4.6. Kiểm thử

```bash
pytest -v
```

### 4.7. Các module đang ở dạng khung

Các hàm sau đã có chữ ký nhưng chưa cài đặt (`NotImplementedError` / `pytest.skip("TODO")`):

- `src/td0.py`: `td0_update(V, s, r, s_next, terminated, alpha, gamma)`, `td0_prediction(episodes)`
- `src/monte_carlo.py`: `monte_carlo_prediction(episodes)`
- `src/nstep_qlearning.py`: `n_step_return(rewards, bootstrap_q, gamma)`, `train_nstep(n, episodes, seed)`
- `src/q_function_approximation.py`: `train_q_network(episodes, seed)`
- `core/discretization/state_discretizer.py`: `discretize(state, bins, bounds)`
- `core/envs/env_factory.py`: `make_cartpole()`
- `core/memory/replay_buffer.py`: `ReplayBuffer`
- `core/networks/q_network.py`: `QNetwork`
- `core/utils/metrics.py`: `summarize(values, last_n=50)`
- `core/utils/plotting.py`: `plot_curves(curves, ylabel, title, save_path=None)`

> Lưu ý: bản cài đặt chạy được hiện nằm ở các thư mục con `src/td_learning/`, `src/nstep/`, `src/function_approximation/`, `src/utils/`; các file `src/*.py` và `core/` là khung bài tập cần hoàn thiện. Monte Carlo hiện được tích hợp chung trong script TD(0) vs MC (`src/td_learning/td0.py`).

---

## 5. Nội dung 4 phase

Mỗi phase có tài liệu trong `phases/` gồm `theory.md` (lý thuyết), `algorithm.md` (các bước thuật toán) và `qa.md` (câu hỏi ôn tập kèm trả lời mẫu).

### Phase 1 — TD(0) và Monte Carlo
- Rời rạc hoá state CartPole; policy random cố định (bài toán prediction); TD(0) cập nhật ngay sau mỗi bước (bootstrapping), Monte Carlo first-visit cập nhật sau khi hết episode bằng return `G`.
- Đo sai số `|V_TD(s) − V_MC(s)|` trung bình trên các state đã ghé thăm mỗi episode.
- Code: `src/td_learning/td0.py`; tài liệu: `phases/phase1_td0/`, notebook `01_td0.ipynb`.

### Phase 2 — n-step Q-learning
- Lưu `(s, a, r)` vào buffer; khi đủ `n` bước tính `G_t^(n) = Σ γ^i r_{t+i} + γ^n max_a Q(s_{t+n}, a)` rồi cập nhật `Q(s_t, a_t) ← Q + α[G − Q]`; xử lý các bước còn lại khi hết episode.
- So sánh `n = 1, 3, 5` về tốc độ học và độ ổn định.
- Code: `src/nstep/nstep_qlearning.py`; tài liệu: `phases/phase2_nstep/`, notebook `02_nstep.ipynb`.

### Phase 3 — Q-function Approximation
- Thay Q-table bằng `QNetwork` nhận state liên tục 4 chiều, xuất 2 Q-value; target `r + γ max_a' Q_θ(s',a')` (không gradient), MSE loss, backpropagation bằng Adam.
- Huấn luyện trực tuyến từng transition (chưa có replay/target network); theo dõi loss và reward.
- Code: `src/function_approximation/{q_network,train_qnetwork}.py`; tài liệu: `phases/phase3_function_approximation/`, notebook `03_function_approximation.ipynb`.

### Phase 4 — So sánh tổng hợp
- Đọc kết quả phase 1–3, so TD(0) với MC bằng sai số; so n-step, Q-table và Q-network bằng reward; lập bảng và kết luận.
- TD(0)/MC là prediction nên không so trực tiếp reward với các thuật toán control.
- Tài liệu: `phases/phase4_comparison/`, notebook `04_comparison.ipynb`.

---

## 6. Kiểm thử

Các file test trong `tests/` hiện là khung với `pytest.skip("TODO")`:

| File | Test dự kiến | Nội dung kiểm tra |
|---|---|---|
| `tests/test_discretizer.py` | `test_out_of_range_is_clipped` | State vượt biên được clip về bin đầu/cuối hợp lệ |
| `tests/test_nstep.py` | `test_short_episode_return` | Episode ngắn hơn `n` bước trả return không bootstrap |
| `tests/test_q_network.py` | `test_output_shape` | `QNetwork` trả shape `(batch, n_actions)` |
| `tests/test_td0.py` | `test_terminal_no_bootstrap` | Trạng thái kết thúc không cộng `γV(s')` |

Chạy:

```bash
pytest -v
```

---

## 7. Kết quả, báo cáo và tài liệu tham khảo

### Kết quả
- Biểu đồ được lưu trong `results/plots/`: `td0_vs_mc_error.png`, `nstep{n}_curve.png`, `qnetwork_reward.png`, `qnetwork_loss.png`.
- Kết quả tổng hợp theo phase nằm trong `results/phase1_td0/` … `results/phase4_comparison/`, dữ liệu thô trong `results/data/`.

### Báo cáo
- Báo cáo tổng hợp: `reports/report.md` (5 mục: 4 phase + Kết luận).
- Tài liệu từng phase: `phases/phaseX_*/theory.md`, `algorithm.md`, `qa.md`.

### Tài liệu tham khảo
- Sutton & Barto (2018), *Reinforcement Learning: An Introduction* (2nd ed.), Ch. 5–7, 9, MIT Press.
- [Gymnasium — CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
