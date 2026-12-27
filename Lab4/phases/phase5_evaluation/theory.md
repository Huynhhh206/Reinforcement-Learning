# Phase 5: Đánh giá và ablation (4.5)

## 5.1. Mục tiêu

Sau khi đã có DQN đầy đủ (Q-network + Experience Replay + Target Network), cần:

1. **Đánh giá đúng** chất lượng policy học được (không chỉ nhìn loss).
2. **Ablation**: tắt từng thành phần/đổi siêu tham số để thấy đóng góp của từng yếu tố.
3. **So sánh với baseline**: Random agent và Q-learning dạng bảng trên CartPole rời rạc hoá.
4. Chạy **nhiều seed** để đánh giá độ ổn định và báo cáo mean ± std.

## 5.2. Đánh giá policy như thế nào?

### Nguyên tắc

- **Tách môi trường đánh giá khỏi quá trình train**: sau khi train xong, tạo môi trường (hoặc reset)
  mới, chạy policy **tham lam** với `ε = 0`, **không cập nhật mạng**, **không lưu replay**.
- Dùng `torch.no_grad()` và `q_network.eval()` khi chọn action:
  `a = argmax_a Q_θ(s, a)`.
- Chạy `episodes` episode (ví dụ 100), mỗi episode reset với seed xác định
  `seed + episode` để tái lập.
- Ghi reward từng episode → tính `mean`, `std` trên `last_n = 50` episode cuối
  (hàm `core/utils/metrics.py: summarize(values, last_n=50)` — hiện là khung).

### Các chỉ số

| Chỉ số | Ý nghĩa |
|---|---|
| Episode reward (đường cong) | Tổng phần thưởng mỗi episode trong train/eval; với CartPole, tối đa 500 |
| Mean reward (last 50) | Chất lượng policy cuối quá trình; ổn định hơn nhìn từng episode |
| Std reward | Mức dao động giữa các episode |
| Learning curve | Reward theo episode kèm trung bình trượt (window 20) |
| Loss curve | MSE loss theo training step — chỉ đo mức khớp target, **không** trực tiếp đo policy |
| Số bước hội tụ | Episode/bước đạt ngưỡng reward (ví dụ CartPole ≥ 475/500) |
| Thời gian chạy | Chi phí tính toán giữa các cấu hình (tuỳ chọn) |

Ngưỡng tham khảo CartPole-v1: giải được khi trung bình 100 episode liên tiếp ≥ 475.
(Tuyệt đối không suy diễn "loss thấp ⇒ policy tốt": loss thấp chỉ nghĩa là Q dự đoán khớp target,
mà target có thể sai do overestimation hoặc policy kém.)

### Báo cáo nhiều seed

- Huấn luyện mỗi cấu hình với các seed `SEEDS = (0, 1, 2)` (có thể thêm), mỗi seed:
  seed môi trường, seed chọn action, seed replay buffer.
- Với mỗi cấu hình báo cáo `mean ± std` của mean-reward-cuối (trên các seed), kèm đường cong
  trung bình (có thể tô vùng ±1 std).
- Với chỉ 3 seed, std chỉ mang tính tham khảo; kết luận nên dựa trên xu hướng nhất quán giữa các seed.

## 5.3. Thiết kế ablation

**Nguyên tắc: mỗi thí nghiệm chỉ thay đổi đúng một yếu tố**, giữ nguyên các tham số còn lại
(control variables) và cùng seed, cùng số episode.

### Danh sách cấu hình

| Mã cấu hình | Thay đổi so với baseline | Mục đích quan sát |
|---|---|---|
| `baseline` (DQN đầy đủ) | Replay ON, Target ON, lr=1e-3, ε_decay=0.995, batch=64 | Chuẩn so sánh |
| `no_replay` | `--no-replay` | Tác động của việc phá tương quan & tái sử dụng dữ liệu |
| `no_target` | `--no-target-network` | Tác động của việc ổn định target |
| `lr_high` / `lr_low` | đổi `--lr` (ví dụ 1e-2 / 1e-4) | Độ nhạy learning rate |
| `eps_slow` / `eps_fast` | đổi `--epsilon-decay` (ví dụ 0.999 / 0.95) | Khám phá quá lâu vs khai thác quá sớm |
| `batch_small` / `batch_large` | đổi `--batch-size` (ví dụ 32 / 256) | Phương sai gradient vs tốc độ |
| `seed` (0,1,2) | chạy lặp baseline theo seed | Đánh giá độ ổn định |

### Kỳ vọng định tính (cần kiểm chứng bằng số liệu thực tế)

- **Baseline**: reward tăng dần, hội tụ ổn định hơn các biến thể thiếu thành phần.
- **Không replay**: học trên từng transition tương quan; đường reward nhiễu hơn, có thể học được
  trên CartPole nhưng chậm/kém ổn định hơn; loss dao động mạnh.
- **Không target network**: target di động; dễ dao động, đôi khi Q tăng vọt hoặc sụp reward.
- **lr quá cao**: loss phân kỳ/dao động, reward sụp; **lr quá thấp**: học rất chậm.
- **ε decay quá chậm**: khám phá kéo dài, reward tăng chậm; **quá nhanh**: kẹt ở policy kém.
- **Batch nhỏ**: gradient nhiễu; **batch lớn**: ổn định hơn nhưng tốn thời gian mỗi bước.

> Các kỳ vọng trên là giả thuyết khoa học để kiểm chứng, không phải kết quả đo sẵn.
> Khi chạy thực tế, ghi lại đúng số liệu vào `results/` và báo cáo trung thực.

## 5.4. Baseline

### Random agent
Chọn action ngẫu nhiên đều `a ~ Uniform({1..|A|})`, không học. Với CartPole, reward trung bình
vào khoảng vài chục (khoảng 20–25 là điển hình), là mốc thấp nhất cần vượt qua.
Hàm dự kiến: `src/baselines.py: run_random(env_name, episodes, seed)` (khung).

### Q-learning dạng bảng trên CartPole rời rạc hoá
- Rời rạc hoá 4 chiều state (vị trí xe, vận tốc xe, góc sào, vận tốc góc sào) thành các khoảng rời rạc,
  ví dụ `1 × 1 × 6 × 12` (72 trạng thái) hoặc các tổ hợp `2 × 2 × 8 × 8`...
- Chọn các ngưỡng biên thực tế của CartPole:
  - vị trí xe: `[-2.4, 2.4]`, vận tốc: `[-3, 3]`,
  - góc sào: `[-0.2095, 0.2095]` rad (~±12°), vận tốc góc: `[-3.5, 3.5]`.
- Q-table khởi tạo 0; cập nhật Q-learning: `Q[s,a] ← Q[s,a] + α(r + γ max_a' Q[s',a'] − Q[s,a])`
  (nếu state ngoài khoảng rời rạc có thể trả về state cuối/kẹp biên).
- Không cần replay/target network nhưng cần ε-greedy.
- So sánh với DQN: Q-table hội tụ nhanh hơn trên môi trường nhỏ nhưng bị giới hạn bởi rời rạc hoá;
  DQN học trực tiếp state liên tục và tổng quát hoá.
- Hàm dự kiến: `src/baselines.py: run_q_learning(episodes, seed)` (khung).

## 5.5. Quy trình đánh giá chuẩn

```
for mỗi cấu hình trong danh sách ablation:
    for seed trong SEEDS:
        model, train_rewards, losses ← train_dqn(cấu hình, seed)
        eval_mean, eval_std ← evaluate(model, env, episodes=100, ε=0)
        lưu: train_rewards, losses, eval_mean, eval_std, config
vẽ:
    - reward theo episode (mean ± std qua các seed)
    - loss theo training step
    - bảng so sánh mean reward cuối, số bước hội tụ, ...
```

Với code hiện tại, CLI `src.agents.dqn_agent` đã chạy được từng cấu hình và lưu
`results/data/{tag}_config.json` + `results/plots/{tag}_reward.png`, `{tag}_loss.png`.
Các hàm `src/evaluate.py`, `src/experiments.py`, `src/baselines.py` mới là khung cần bổ sung.

Lệnh ví dụ:

```bash
python -m src.agents.dqn_agent --env cartpole --episodes 500 --seed 0
python -m src.agents.dqn_agent --env cartpole --episodes 500 --no-replay --seed 0
python -m src.agents.dqn_agent --env cartpole --episodes 500 --no-target-network --seed 0
python -m src.agents.dqn_agent --env cartpole --episodes 500 --lr 1e-2 --seed 0
```

## 5.6. Mẫu bảng kết quả

Điền số liệu thực tế sau khi chạy (mean ± std trên các seed, `last_n = 50`):

| Cấu hình | Eval mean reward | Train mean (last 50) | Số episode hội tụ | Ghi chú |
|---|---|---|---|---|
| Random | ... | — | — | Baseline ngẫu nhiên |
| Q-learning bảng | ... | — | — | State rời rạc hoá |
| DQN đầy đủ (baseline) | ... | ... | ... | Replay + Target |
| `--no-replay` | ... | ... | ... | Ablation replay |
| `--no-target-network` | ... | ... | ... | Ablation target |
| `--lr 1e-2` | ... | ... | ... | Ablation lr |
| `--epsilon-decay 0.95` | ... | ... | ... | Ablation ε |
| `--batch-size 32` | ... | ... | ... | Ablation batch |

## 5.7. Những bẫy thường gặp khi đánh giá

- **Đánh giá trên môi trường train** hoặc vẫn còn `ε > 0` → điểm bị nhiễu bởi khám phá.
- **Không tắt cập nhật** trong eval → mạng bị thay đổi bởi dữ liệu test.
- **Chỉ chạy một seed** rồi kết luận → Deep RL rất nhạy seed; cần nhiều seed và báo cáo std.
- **Nhầm loss thấp với policy tốt** → xem thêm reward thực tế.
- **Thay đổi nhiều tham số cùng lúc** → không quy được nguyên nhân cho yếu tố nào.
- **Chọn cấu hình dựa trên eval test** quá mức → nên tách tập đánh giá/sử dụng seed khác cho báo cáo cuối.
- **Bỏ qua thời gian/chi phí** → so sánh cả thời gian huấn luyện nếu kết luận về hiệu quả.

## 5.8. Tóm tắt

| Hạng mục | Nội dung |
|---|---|
| Đánh giá | ε = 0, không cập nhật mạng, nhiều episode, `no_grad` |
| Chỉ số chính | Eval mean reward, learning curve, loss curve |
| Ablation | Tắt replay, tắt target, đổi lr / ε decay / batch size |
| Baseline | Random agent, Q-learning bảng trên CartPole rời rạc hoá |
| Độ tin cậy | Nhiều seed `(0,1,2)`, báo cáo mean ± std |
| Đầu ra | `results/phase5_evaluation/`, `results/plots/`, `results/data/`, `reports/report.md` |
