# Lab 4: Deep Q-Network (DQN)

Triển khai và đánh giá **Deep Q-Network** trên các môi trường Gymnasium, đi từ Q-network, DQN cơ bản, Experience Replay, Target Network đến đánh giá và ablation.

> **Trạng thái:** `src/agents/dqn_agent.py` đã cài đặt đầy đủ (Q-network + Replay buffer + Target network + cờ bật/tắt từng thành phần). Một số module khung trong `core/`, `src/train.py`, `src/evaluate.py`, `src/experiments.py`, `src/baselines.py` và các test đang ở dạng TODO/skeleton.

---

## 1. Giới thiệu

DQN là phương pháp học tăng cường sâu (deep RL) kết hợp Q-learning với mạng nơ-ron để xấp xỉ hàm giá trị hành động `Q(s, a; θ)`. Lab gồm 5 phase:

| Phase | Nội dung | Mục tiêu |
|---|---|---|
| 1 | Q-network (4.1) | Xây dựng mạng MLP nhận state vector, xuất Q-value cho từng action |
| 2 | DQN cơ bản (4.2) | Vòng lặp ε-greedy, tính target và cập nhật mạng bằng MSE loss |
| 3 | Experience Replay (4.3) | Lưu `(s, a, r, s', done)` và lấy mẫu mini-batch ngẫu nhiên để phá tương quan |
| 4 | Target Network (4.4) | Dùng mạng target riêng, đồng bộ định kỳ mỗi `N` bước để ổn định target |
| 5 | Đánh giá và ablation (4.5) | So sánh baseline, tắt replay, tắt target network, đổi siêu tham số |

Công thức cập nhật:

```
y = r + γ · max_{a'} Q_target(s', a')     (0 nếu done)
Loss = (y − Q(s, a))²
```

Môi trường hỗ trợ (xem `src/envs/env_factory.py`):

| Khóa CLI | Gymnasium ID |
|---|---|
| `cartpole` | `CartPole-v1` |
| `lunarlander` | `LunarLander-v3` |
| `bipedalwalker` | `BipedalWalker-v3` |

---

## 2. Cấu trúc thư mục

```
Lab4/
├── config/
│   └── settings.py              # Siêu tham số dùng chung (GAMMA, LR, BATCH_SIZE, ...)
├── core/                        # Thư viện dùng chung (khung)
│   ├── envs/env_factory.py      # make_env(name)
│   ├── memory/replay_buffer.py  # ReplayBuffer (khung)
│   ├── networks/q_network.py    # QNetwork (khung)
│   └── utils/                   # metrics.py, plotting.py
├── src/                         # Thuật toán chính
│   ├── agents/dqn_agent.py      # DQN hoàn chỉnh + CLI huấn luyện
│   ├── networks/q_network.py    # QNetwork (nn.Sequential MLP)
│   ├── buffer/replay_buffer.py  # ReplayBuffer (deque + sample ngẫu nhiên)
│   ├── envs/env_factory.py      # make_env(env_key)
│   ├── utils/plotting.py        # plot_learning_curve, plot_loss_curve
│   ├── train.py                 # Khung train(env_name, config, seed)
│   ├── evaluate.py              # Khung evaluate(model, env_name, episodes)
│   ├── experiments.py           # Khung run_ablation(seeds)
│   ├── baselines.py             # Khung baseline random / Q-table
│   └── dqn_agent.py             # Khung lớp DQNAgent
├── notebooks/
│   ├── 01_qnetwork.ipynb
│   ├── 02_dqn.ipynb
│   ├── 03_experience_replay.ipynb
│   ├── 04_target_network.ipynb
│   └── 05_evaluation.ipynb
├── phases/                      # Lý thuyết, thuật toán, Q&A từng phase
│   ├── phase1_qnetwork/         #   theory.md, algorithm.md, qa.md
│   ├── phase2_dqn/
│   ├── phase3_experience_replay/
│   ├── phase4_target_network/
│   └── phase5_evaluation/
├── tests/
│   ├── test_q_network.py
│   ├── test_replay_buffer.py
│   └── test_dqn_agent.py
├── results/
│   ├── data/                    # File JSON cấu hình / kết quả
│   ├── plots/                   # Biểu đồ reward, loss
│   └── phase1_qnetwork/ ... phase5_evaluation/
├── reports/
│   └── report.md                # Báo cáo tổng hợp
├── requirements.txt
└── README.md
```

---

## 3. Cài đặt

Yêu cầu: Python 3.9+ (khuyến nghị 3.10/3.11), `pip`.

```bash
# (Tùy chọn) tạo môi trường ảo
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
| `gymnasium[box2d]` | Môi trường CartPole, LunarLander, BipedalWalker |
| `numpy` | Tính toán mảng, random seed |
| `matplotlib` | Vẽ biểu đồ reward/loss |
| `torch` | Xây dựng và huấn luyện Q-network |
| `jupyter` | Chạy notebooks |
| `pytest` | Chạy kiểm thử |

> Mọi lệnh bên dưới chạy từ thư mục gốc `Lab4/`. PyTorch tự động dùng CUDA nếu có, ngược lại dùng CPU.

---

## 4. Cách sử dụng

### 4.1. Huấn luyện DQN

```bash
# Baseline đầy đủ (replay + target network) trên CartPole
python -m src.agents.dqn_agent --env cartpole --episodes 500

# Ablation: tắt Experience Replay
python -m src.agents.dqn_agent --env cartpole --episodes 500 --no-replay

# Ablation: tắt Target Network
python -m src.agents.dqn_agent --env cartpole --episodes 500 --no-target-network

# Môi trường khác
python -m src.agents.dqn_agent --env lunarlander --episodes 500
```

Tham số dòng lệnh:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--env` | `cartpole` | Môi trường: `cartpole`, `lunarlander`, `bipedalwalker` |
| `--episodes` | `500` | Số episode huấn luyện |
| `--gamma` | `0.99` | Hệ số chiết khấu γ |
| `--lr` | `1e-3` | Learning rate của Adam |
| `--batch-size` | `64` | Kích thước mini-batch lấy từ replay buffer |
| `--epsilon-decay` | `0.995` | Hệ số suy giảm ε mỗi episode (ε min = 0.01) |
| `--target-update-every` | `200` | Số bước giữa hai lần đồng bộ target network |
| `--no-replay` | tắt | Học online trực tiếp trên từng transition |
| `--no-target-network` | tắt | Dùng chính mạng đang train làm target |
| `--seed` | `42` | Seed cho môi trường, random action và replay buffer |

Đầu ra sau khi chạy:

- `results/plots/{tag}_reward.png` — reward theo episode kèm trung bình trượt 20.
- `results/plots/{tag}_loss.png` — loss theo training step.
- `results/data/{tag}_config.json` — cấu hình và `mean_reward_last_50`.

Trong đó `tag` là `{env}`, thêm hậu tố `_noreplay` và/hoặc `_notarget` tùy cờ ablation.

### 4.2. Siêu tham số dùng chung

`config/settings.py`:

| Hằng số | Giá trị |
|---|---|
| `GAMMA` | `0.99` |
| `LR` | `1e-3` |
| `BATCH_SIZE` | `64` |
| `BUFFER_SIZE` | `10000` |
| `TARGET_UPDATE` | `200` |
| `EPSILON_DECAY` | `0.995` |
| `SEEDS` | `(0, 1, 2)` |

### 4.3. Notebooks

```bash
jupyter notebook notebooks/
```

Mở lần lượt `01_qnetwork.ipynb` → `05_evaluation.ipynb` để theo dõi từng phase.

### 4.4. Kiểm thử

```bash
pytest -v
```

### 4.5. Các module đang ở dạng khung

Các hàm sau đã có chữ ký nhưng chưa cài đặt (`NotImplementedError` / `pytest.skip("TODO")`):

- `src/train.py: train(env_name, config, seed)`
- `src/evaluate.py: evaluate(model, env_name, episodes)`
- `src/experiments.py: run_ablation(seeds)`
- `src/baselines.py: run_random(...)`, `run_q_learning(...)`
- `src/dqn_agent.py: DQNAgent` (khung lớp)
- `core/`: `make_env`, `ReplayBuffer`, `QNetwork`, `metrics.summarize`, `plotting.plot_curves`

---

## 5. Nội dung 5 phase

Mỗi phase có tài liệu trong `phases/` gồm `theory.md` (lý thuyết), `algorithm.md` (các bước thuật toán) và `qa.md` (câu hỏi ôn tập).

### Phase 1 — Q-network (4.1)
- Kiến trúc `QNetwork(state_dim, n_actions, hidden_dim=128)` trong `src/networks/q_network.py`:
  `Linear(state_dim → 128) → ReLU → Linear(128 → 128) → ReLU → Linear(128 → n_actions)`.
- Input là state vector, output là Q-value cho từng action.
- Tài liệu: `phases/phase1_qnetwork/`, notebook `01_qnetwork.ipynb`.

### Phase 2 — DQN cơ bản (4.2)
- Chọn action ε-greedy, thực hiện bước môi trường, nhận `(r, s')`.
- Tính target, MSE loss giữa `Q(s, a)` và target, backpropagation bằng Adam.
- Giảm ε sau mỗi episode: `ε ← max(0.01, ε · 0.995)`.
- Tài liệu: `phases/phase2_dqn/`, notebook `02_dqn.ipynb`.

### Phase 3 — Experience Replay (4.3)
- `ReplayBuffer(capacity=10000, seed=42)` dùng `deque(maxlen=capacity)`.
- `push(state, action, reward, next_state, done)` và `sample(batch_size)` trả về mảng NumPy.
- Chỉ bắt đầu train khi buffer có ít nhất `batch_size` mẫu; phá tương quan giữa các transition liên tiếp.
- Tài liệu: `phases/phase3_experience_replay/`, notebook `03_experience_replay.ipynb`.

### Phase 4 — Target Network (4.4)
- Khởi tạo `target_network` bằng cách copy trọng số từ `q_network`, đặt chế độ `eval()`.
- Target dùng mạng target; mỗi `target_update_every` bước thì đồng bộ `target_network ← q_network`.
- Tài liệu: `phases/phase4_target_network/`, notebook `04_target_network.ipynb`.

### Phase 5 — Đánh giá và ablation (4.5)
- So sánh DQN đầy đủ với các biến thể tắt replay / tắt target network và thay đổi `lr`, `epsilon_decay`, `batch_size`.
- Đánh giá với `ε = 0` (không cập nhật mạng), chạy nhiều seed `(0, 1, 2)`.
- Vẽ reward theo episode, loss theo iteration, tổng hợp bảng so sánh.
- Tài liệu: `phases/phase5_evaluation/`, notebook `05_evaluation.ipynb`.

---

## 6. Kiểm thử

Các file test trong `tests/` hiện là khung với `pytest.skip("TODO")`:

| File | Test dự kiến | Nội dung kiểm tra |
|---|---|---|
| `tests/test_q_network.py` | `test_output_shape` | Output của `QNetwork` có shape `(batch, n_actions)` |
| `tests/test_replay_buffer.py` | `test_capacity_limit` | Buffer không vượt quá `capacity` |
| | `test_sample_shape` | Batch sample trả đúng shape và dtype |
| `tests/test_dqn_agent.py` | `test_target_sync` | Target network đồng bộ đúng sau `N` bước |
| | `test_terminal_target_is_reward` | Target của transition kết thúc bằng `r` (không cộng γ·max Q) |

Chạy:

```bash
pytest -v
```

---

## 7. Kết quả, báo cáo và tài liệu tham khảo

### Kết quả
- Biểu đồ và dữ liệu được lưu trong `results/plots/` và `results/data/`.
- Mỗi lần chạy CLI ghi lại cấu hình, seed và `mean_reward_last_50` vào `results/data/{tag}_config.json`.
- Kết quả theo từng phase nằm trong `results/phase1_qnetwork/` … `results/phase5_evaluation/`.

### Báo cáo
- Báo cáo tổng hợp: `reports/report.md` (gồm 5 mục tương ứng 5 phase và phần Kết luận).
- Tài liệu từng phase: `phases/phaseX_*/theory.md`, `algorithm.md`, `qa.md`.

### Tài liệu tham khảo
- Mnih et al. (2015), *Human-level control through deep reinforcement learning*, Nature.
- Sutton & Barto (2018), *Reinforcement Learning: An Introduction* (2nd ed.), MIT Press.
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
