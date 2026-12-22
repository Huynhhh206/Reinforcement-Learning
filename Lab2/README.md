# Lab 2 — Single-Agent Reinforcement Learning (FrozenLake)

Giảng viên: PhD Nguyễn Thị Khánh Tiên (tienntk@ut.edu.vn)

## 1. Tổng quan

Lab này cài đặt hai thuật toán Temporal Difference Control trên môi trường FrozenLake
(Gymnasium): **Q-learning** (off-policy) và **SARSA** (on-policy). Mục tiêu là hiểu bản
chất Q-table, chính sách ε-greedy, và sự khác biệt giữa học theo hành động thực tế
(SARSA) và hành động tối ưu giả định (Q-learning).

**Môi trường:** FrozenLake-v1 (state space rời rạc 16 hoặc 64 ô, action space rời rạc 4
hướng, reward +1 khi tới đích, có thể bật `is_slippery=True` để môi trường ngẫu nhiên).

## 2. Cấu trúc thư mục

```
lab2-frozenlake/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── envs/
│   │   └── frozenlake_setup.py     # khởi tạo env, in state/action space, reward, terminal
│   ├── agents/
│   │   ├── q_learning.py           # Q-table, epsilon-greedy, update off-policy
│   │   └── sarsa.py                # Q-table, epsilon-greedy, update on-policy
│   └── utils/
│       └── plotting.py             # vẽ learning curve chung cho 2 thuật toán
├── notebooks/
│   └── 01_qlearning_vs_sarsa.ipynb
├── results/
│   ├── data/                       # Q-table đã train, log reward/episode
│   └── plots/                      # learning curve, so sánh epsilon decay
└── reports/                        # trả lời 5 câu hỏi (mục C đề bài)
```

## 3. Cài đặt

```bash
cd đường_dẫn_đến/lab2-frozenlake
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 4. Cách chạy

```bash
python -m src.agents.q_learning --episodes 5000 --is-slippery false
python -m src.agents.sarsa --episodes 5000 --is-slippery false

# So sánh 2 thuật toán trên cùng 1 biểu đồ, với is_slippery=True
python -m src.agents.q_learning --episodes 5000 --is-slippery true
python -m src.agents.sarsa --episodes 5000 --is-slippery true
```

Learning curve của cả hai thuật toán được vẽ chung trên một biểu đồ (`results/plots/`)
để so sánh trực tiếp, theo đúng yêu cầu Bài 2 của đề.
