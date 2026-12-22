# Lab 4 — Deep Q-Network (DQN)

Giảng viên: PhD Nguyễn Thị Khánh Tiên (tienntk@ut.edu.vn)

## 1. Tổng quan

Lab này xây dựng DQN hoàn chỉnh từ ba thành phần cốt lõi: **Q-function
Approximation** (mạng neural thay Q-table), **Experience Replay** (giảm
correlation giữa các sample), và **Target Network** (ổn định training). Kết
thúc bằng việc so sánh DQN với Random Agent và với Q-learning dạng bảng.

**Môi trường:** Gymnasium — CartPole-v1 (chính), có thể mở rộng sang
LunarLander, BipedalWalker. **Framework:** PyTorch.

## 2. Cấu trúc thư mục

```
lab4-dqn/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── networks/
│   │   └── q_network.py           # kien truc MLP xap xi Q(s,a;theta)
│   ├── buffer/
│   │   └── replay_buffer.py       # experience replay: luu + sample mini-batch
│   ├── agents/
│   │   └── dqn_agent.py           # epsilon-greedy, train_step, target network update
│   ├── envs/
│   │   └── env_factory.py         # tao CartPole / LunarLander / BipedalWalker
│   └── utils/
│       └── plotting.py
├── notebooks/
│   ├── 01_dqn_cartpole.ipynb
│   ├── 02_ablation_no_replay.ipynb
│   ├── 03_ablation_no_target_network.ipynb
│   └── 04_compare_dqn_qlearning_random.ipynb
├── results/
│   ├── data/
│   └── plots/
└── reports/                        # trả lời câu hỏi mục 4.1–4.5
```

## 3. Cài đặt

```bash
cd đường_dẫn_đến/lab4-dqn
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`gymnasium[box2d]` cần cho LunarLander/BipedalWalker; nếu chỉ chạy CartPole
có thể bỏ qua extra này.

## 4. Cách chạy

```bash
# DQN đầy đủ (replay + target network) trên CartPole
python -m src.agents.dqn_agent --env cartpole --episodes 500

# Ablation — yêu cầu mục 4.5
python -m src.agents.dqn_agent --env cartpole --episodes 500 --no-replay
python -m src.agents.dqn_agent --env cartpole --episodes 500 --no-target-network

# Thử nghiệm thay đổi siêu tham số
python -m src.agents.dqn_agent --env cartpole --episodes 500 --lr 0.0001
python -m src.agents.dqn_agent --env cartpole --episodes 500 --epsilon-decay 0.99
python -m src.agents.dqn_agent --env cartpole --episodes 500 --batch-size 32
```

Mỗi lần chạy lưu: reward theo episode, loss theo iteration (`results/plots/`),
và cấu hình thực nghiệm (seed, lr, batch size, replay bật/tắt, target network
bật/tắt) ra `results/data/` để tái lập.
