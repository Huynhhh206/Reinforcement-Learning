# Phase 4: So sánh tổng hợp — Quy trình

## 1. Mục tiêu
Thu thập kết quả Phase 1–3, chuẩn hoá cách đo, lập bảng so sánh và viết kết luận trong báo cáo.

## 2. Các bước thực hiện

| Bước | Việc làm | Nguồn / đầu ra |
|---|---|---|
| 1 | Chạy Phase 1 nhiều seed | `python -m src.td_learning.td0 --episodes 500 --seed {0,1,2}` → sai số `|V_TD − V_MC|` |
| 2 | Chạy Phase 2 với `n = 1, 3, 5` | `python -m src.nstep.nstep_qlearning --n-step n --episodes 500` → reward |
| 3 | Chạy Phase 3 | `python -m src.function_approximation.train_qnetwork --episodes 300` → reward, loss |
| 4 | Chuẩn hoá chỉ số | Reward TB 50 episode cuối, độ lệch chuẩn, sai số cuối, tốc độ hội tụ |
| 5 | Lập bảng so sánh | Bảng prediction (TD/MC) và bảng control (n-step, Q-network) |
| 6 | Vẽ biểu đồ tổng hợp | Biểu đồ sai số TD/MC, reward `n = 1,3,5`, reward/loss Q-network |
| 7 | Viết kết luận | Cập nhật `reports/report.md`, lưu `results/phase4_comparison/` |

## 3. Bảng so sánh cần điền

### 3.1. Prediction: TD(0) vs Monte Carlo

| Phương pháp | Loại cập nhật | Bias | Variance | Online? | Sai số cuối (TB ± std) |
|---|---|---|---|---|---|
| TD(0) | Từng bước, bootstrap | Cao hơn | Thấp | Có | … |
| Monte Carlo | Cuối episode, return thật | Không | Cao | Không | … |

### 3.2. Control: n-step Q-learning và Q-network

| Phương pháp | State | Reward TB (50 ep cuối) | Độ ổn định (std) | Ghi chú |
|---|---|---|---|---|
| n-step Q-learning (n=1) | Rời rạc hoá `6^4` bin | … | … | TD(0) control, ổn định |
| n-step Q-learning (n=3) | Rời rạc hoá `6^4` bin | … | … | Cân bằng bias–variance |
| n-step Q-learning (n=5) | Rời rạc hoá `6^4` bin | … | … | Lan reward nhanh, variance cao hơn |
| Q-network | Liên tục 4 chiều | … | … | Tổng quát hoá, chưa replay/target |

## 4. Mã giả tổng hợp

```
ket_qua = {}
for seed in SEEDS:
    _, _, errors = td0_vs_montecarlo(episodes=500, seed=seed)
    ket_qua["td_mc_error"][seed] = mean(errors[-50:])

    for n in (1, 3, 5):
        _, rewards = train_nstep_qlearning(n_step=n, episodes=500, seed=seed)
        ket_qua[f"nstep_{n}"][seed] = summarize(rewards, last_n=50)

    _, rewards, losses = train_qnetwork(episodes=300, seed=seed)
    ket_qua["qnetwork"][seed] = summarize(rewards, last_n=50)

bang = mean_std_theo_seed(ket_qua)
ve_bieu_do(bang)
viet_ket_luan(bang)
```

## 5. Sơ đồ luồng

```mermaid
flowchart LR
A[ket qua phase 1: sai so TD/MC] --> D[Bang so sanh prediction]
B[ket qua phase 2: n = 1,3,5] --> E[Bang so sanh control]
C[ket qua phase 3: reward, loss Q-network] --> E
D --> F[Ve bieu do + ket luan]
E --> F
F --> G[reports/report.md + results/phase4_comparison]
```

## 6. Kết quả cần đạt được
- Có bảng số liệu đầy đủ (trung bình nhiều seed, không bỏ trống).
- Nhận xét đúng bản chất: TD(0) vs MC là prediction; n-step và Q-network là control; không so
  reward của TD(0)/MC trực tiếp với reward control.
- Kết luận nêu rõ đánh đổi bias–variance, ưu/nhược điểm của Q-table vs Q-network và động cơ cần
  replay buffer/target network (Lab 4).
