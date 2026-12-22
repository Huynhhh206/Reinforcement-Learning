# Lab 3 — Value-Based Reinforcement Learning

Giảng viên: PhD Nguyễn Thị Khánh Tiên (tienntk@ut.edu.vn)

## 1. Tổng quan

Lab này cài đặt ba nhóm thuật toán giá trị (value-based), làm nền tảng cho Deep
Q-Learning (Chương 5):

1. **TD(0)** — học V(s) bằng bootstrapping, so sánh với Monte Carlo Prediction.
2. **n-step Q-learning** — kết hợp Monte Carlo và TD(0), so sánh n = 1, 3, 5.
3. **Q-function Approximation** — thay Q-table bằng neural network (PyTorch).

**Môi trường:** Gymnasium CartPole-v1. **Framework:** PyTorch (chỉ dùng ở phần 3.3).

## 2. Cấu trúc thư mục

```
lab3-value-based-rl/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── td_learning/
│   │   └── td0.py                      # bang V(s), cap nhat TD(0), so sanh Monte Carlo
│   ├── nstep/
│   │   └── nstep_qlearning.py           # n-step buffer, n-step return, Q-update
│   ├── function_approximation/
│   │   ├── q_network.py                # kien truc mang PyTorch xap xi Q(s,a;theta)
│   │   └── train_qnetwork.py           # training loop, so sanh voi Q-table
│   └── utils/
│       └── plotting.py
├── notebooks/
│   ├── 01_td_vs_montecarlo.ipynb
│   ├── 02_nstep_qlearning.ipynb
│   └── 03_q_network.ipynb
├── results/
│   ├── data/
│   └── plots/
└── reports/                             # trả lời câu hỏi mục 3.1, 3.2, 3.3
```

## 3. Cài đặt

```bash
cd đường_dẫn_đến/lab3-value-based-rl
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 4. Cách chạy

```bash
# 3.1 — TD(0) vs Monte Carlo
python -m src.td_learning.td0 --episodes 500

# 3.2 — n-step Q-learning, so sánh n = 1, 3, 5
python -m src.nstep.nstep_qlearning --n-step 1 --episodes 500
python -m src.nstep.nstep_qlearning --n-step 3 --episodes 500
python -m src.nstep.nstep_qlearning --n-step 5 --episodes 500

# 3.3 — Q-function Approximation (Neural Network)
python -m src.function_approximation.train_qnetwork --episodes 300
```
