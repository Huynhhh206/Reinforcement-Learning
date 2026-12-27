# Thuật toán Phase 5: Đánh giá và ablation

## 1. Mục tiêu

Xác định đóng góp của từng thành phần DQN và so sánh với baseline bằng các thí nghiệm có kiểm soát,
chạy nhiều seed, đánh giá policy với `ε = 0` và lưu kết quả/biểu đồ phục vụ báo cáo.

## 2. Quy trình tổng quát

| Bước | Việc làm | Đầu vào / Đầu ra |
|---|---|---|
| 1 | Chạy baseline DQN đầy đủ | `use_replay=True`, `use_target_network=True`, các tham số mặc định |
| 2 | Tắt Experience Replay | `--no-replay` |
| 3 | Tắt Target Network | `--no-target-network` |
| 4 | Quét siêu tham số | đổi lần lượt `lr`, `epsilon_decay`, `batch_size` |
| 5 | Chạy baseline khác | Random agent; Q-learning bảng trên CartPole rời rạc hoá |
| 6 | Lặp theo seed | `SEEDS = (0, 1, 2)` cho mỗi cấu hình |
| 7 | Đánh giá policy | `ε = 0`, không cập nhật, 100 episode, `torch.no_grad()` |
| 8 | Tổng hợp & vẽ | reward theo episode, loss theo step, bảng mean ± std |

## 3. Các bước chi tiết

### Bước 1 — Chuẩn bị danh sách cấu hình

```
configs = [
  ("baseline",      dict(use_replay=True,  use_target_network=True,  lr=1e-3, eps_decay=0.995, batch=64)),
  ("no_replay",     dict(use_replay=False, use_target_network=True,  lr=1e-3, eps_decay=0.995, batch=64)),
  ("no_target",     dict(use_replay=True,  use_target_network=False, lr=1e-3, eps_decay=0.995, batch=64)),
  ("lr_high",       dict(use_replay=True,  use_target_network=True,  lr=1e-2, eps_decay=0.995, batch=64)),
  ("lr_low",        dict(use_replay=True,  use_target_network=True,  lr=1e-4, eps_decay=0.995, batch=64)),
  ("eps_fast",      dict(use_replay=True,  use_target_network=True,  lr=1e-3, eps_decay=0.95,  batch=64)),
  ("eps_slow",      dict(use_replay=True,  use_target_network=True,  lr=1e-3, eps_decay=0.999, batch=64)),
  ("batch_small",   dict(use_replay=True,  use_target_network=True,  lr=1e-3, eps_decay=0.995, batch=32)),
  ("batch_large",   dict(use_replay=True,  use_target_network=True,  lr=1e-3, eps_decay=0.995, batch=256)),
]
```

Mỗi cấu hình chỉ khác baseline **đúng một** trường (ablation có kiểm soát).

### Bước 2 — Huấn luyện nhiều seed

```
for (ten, cfg) in configs:
    for seed in SEEDS:                         # (0, 1, 2)
        model, rewards, losses ← train_dqn(
            env_key="cartpole", episodes=500, seed=seed, **cfg
        )
        lưu (rewards, losses) theo ten/seed vào results/phase5_evaluation/
```

### Bước 3 — Đánh giá policy (greedy, không cập nhật)

```
function evaluate(model, env_key, episodes=100, seed=0):
    model.eval()
    reward_list ← []
    for i in 0..episodes-1:
        s ← env.reset(seed=seed + i)
        done ← False; total ← 0
        while not done:
            với no_grad:
                a ← argmax(model(s))
            s, r, terminated, truncated ← env.step(a)
            done ← terminated or truncated
            total ← total + r
        reward_list.append(total)
    return mean(reward_list[-50:]), std(reward_list[-50:])
```

Lưu ý: không `buffer.push`, không `loss.backward`, không `optimizer.step`, ε luôn bằng 0.

### Bước 4 — Baseline

```
# Random agent
for seed in SEEDS:
    rewards ← []
    for i in 0..episodes-1:
        s ← reset(seed + i)
        while not done:
            a ~ Uniform(0, n_actions - 1)
            s, r, done ← step(a)
            total += r
        rewards.append(total)
    ghi mean/std

# Q-learning dạng bảng trên CartPole rời rạc hoá
for seed in SEEDS:
    khởi tạo Q_table = 0 kích thước (số ô rời rạc × n_actions)
    for episode:
        s ← rời rạc hoá(reset())
        while not done:
            a ← ε-greedy(Q_table[s])
            s', r, done ← step(a)
            s' ← rời rạc hoá(s')
            Q_table[s,a] ← Q_table[s,a] + α(r + γ·max Q_table[s']·(1−done) − Q_table[s,a])
            s ← s'
        ε ← max(ε_min, ε · ε_decay)
    ghi mean/std
```

Rời rạc hoá gợi ý: chia state 4 chiều thành các khoảng theo biên môi trường (ví dụ
`1 × 1 × 6 × 12` hoặc `2 × 2 × 8 × 8`), kẹp (clip) state ngoài biên về ô cuối.

### Bước 5 — Tổng hợp và vẽ

- Với mỗi cấu hình: đường reward trung bình qua các seed (và vùng ±1 std nếu muốn),
  đường loss theo training step.
- Lập bảng so sánh: eval mean reward, train mean (last 50), số episode hội tụ, thời gian chạy.
- Ghi kết quả vào `results/phase5_evaluation/`, biểu đồ vào `results/plots/`, tổng hợp vào
  `reports/report.md`.

## 4. Luồng xử lý

```mermaid
flowchart LR
    A["Danh sách cấu hình ablation"] --> B["Với mỗi seed (0,1,2)<br/>train_dqn"]
    B --> C["Với mỗi cấu hình<br/>evaluate ε=0, no_grad"]
    C --> D["Tổng hợp mean ± std"]
    B --> E["Random agent<br/>Q-learning bảng"]
    E --> D
    D --> F["Vẽ reward/loss<br/>Bảng so sánh"]
    F --> G["results/ + reports/report.md"]
```

## 5. Ánh xạ code và lệnh chạy

| Chức năng | Trạng thái | Vị trí / Lệnh |
|---|---|---|
| Train một cấu hình | Đã cài đặt | `python -m src.agents.dqn_agent ...` |
| Đánh giá model | Khung TODO | `src/evaluate.py: evaluate(model, env_name, episodes)` |
| Chạy ablation qua seed | Khung TODO | `src/experiments.py: run_ablation(seeds)` |
| Baseline random / Q-table | Khung TODO | `src/baselines.py: run_random`, `run_q_learning` |
| Tóm tắt last_n | Khung TODO | `core/utils/metrics.py: summarize(values, last_n=50)` |
| Vẽ nhiều đường | Khung TODO | `core/utils/plotting.py: plot_curves(...)` |
| Vẽ reward/loss (1 cấu hình) | Đã cài đặt | `src/utils/plotting.py` (dùng trong CLI) |

Lệnh chạy thủ công từng cấu hình (CLI `src.agents.dqn_agent` tự lưu plot + JSON):

```bash
# Baseline
python -m src.agents.dqn_agent --env cartpole --episodes 500 --seed 0
python -m src.agents.dqn_agent --env cartpole --episodes 500 --seed 1
python -m src.agents.dqn_agent --env cartpole --episodes 500 --seed 2

# Ablation tắt replay / target
python -m src.agents.dqn_agent --env cartpole --episodes 500 --no-replay --seed 0
python -m src.agents.dqn_agent --env cartpole --episodes 500 --no-target-network --seed 0

# Ablation siêu tham số
python -m src.agents.dqn_agent --env cartpole --episodes 500 --lr 1e-2 --seed 0
python -m src.agents.dqn_agent --env cartpole --episodes 500 --epsilon-decay 0.95 --seed 0
python -m src.agents.dqn_agent --env cartpole --episodes 500 --batch-size 32 --seed 0
```

Đầu ra mỗi lần chạy:

- `results/plots/{tag}_reward.png`, `results/plots/{tag}_loss.png`
- `results/data/{tag}_config.json` chứa cấu hình và `mean_reward_last_50`
- `tag = env` (+ `_noreplay`, `_notarget` tương ứng cờ ablation)

Lưu ý: vì CLI đặt tên theo `tag`, chạy lại cùng cấu hình với seed khác sẽ ghi đè file cũ;
khi làm báo cáo nhiều seed nên copy/đổi tên có kèm seed hoặc cài đặt `run_ablation` để lưu riêng.

## 6. Mẫu bảng so sánh đầu ra

| Cấu hình | Seed 0 | Seed 1 | Seed 2 | Mean ± Std (eval) | Ghi chú |
|---|---|---|---|---|---|
| Random | ... | ... | ... | ... | Baseline |
| Q-learning bảng | ... | ... | ... | ... | State rời rạc |
| DQN baseline | ... | ... | ... | ... | Replay + Target |
| `--no-replay` | ... | ... | ... | ... | |
| `--no-target-network` | ... | ... | ... | ... | |
| `--lr 1e-2` | ... | ... | ... | ... | |
| `--epsilon-decay 0.95` | ... | ... | ... | ... | |
| `--batch-size 32` | ... | ... | ... | ... | |

## 7. Tiêu chí kết luận hợp lệ

- Kết luận dựa trên **trung bình nhiều seed**, không dựa trên 1 seed đơn lẻ.
- So sánh công bằng: cùng `env`, cùng `episodes`, cùng seed set; chỉ khác đúng một yếu tố cho ablation.
- Báo cáo cả biểu đồ reward/loss và bảng số liệu; nêu rõ ngưỡng/kết quả hội tụ.
- Nhận xét khác biệt có nhất quán giữa các seed không; nếu chênh lệch nhỏ hơn std thì không khẳng định
  yếu tố đó có tác động.
