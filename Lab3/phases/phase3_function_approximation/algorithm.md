# Phase 3: Q-function Approximation — Thuật toán

## 1. Mục tiêu
Cài đặt Q-network xấp xỉ `Q_θ(s,a)` cho CartPole, kiểm tra forward pass và huấn luyện trực tuyến
bằng TD target + MSE loss + Adam; vẽ reward và loss.

## 2. Các bước thực hiện

| Bước | Việc làm | Chi tiết |
|---|---|---|
| 1 | Tạo mạng và thử forward | `QNetwork(4, 2, hidden_dim=64)`; input `(1, 4)` → output `(1, 2)` |
| 2 | Khởi tạo optimizer và bộ đếm | `Adam(lr=1e-3)`, `epsilon = 1.0`, `rng`, chọn `device` (CUDA/CPU) |
| 3 | Mỗi episode: reset | `obs = env.reset(seed=seed+episode)`; đếm `total_reward`, `total_loss`, `steps` |
| 4 | Chọn action ε-greedy từ mạng | Với xác suất `ε` ngẫu nhiên; ngược lại forward `Q_θ(s,·)` và lấy `argmax` |
| 5 | Step môi trường, lưu transition | Nhận `obs', r, terminated, truncated, info`; `done = terminated or truncated` |
| 6 | Tính Q dự đoán và target | `q = Q_θ(s)[0, a]`; `target = r` nếu done, ngược lại `r + γ · max Q_θ(s')` (không gradient) |
| 7 | Tính MSE loss và backprop | `loss = MSE(q, target)`; `zero_grad`, `backward`, `optimizer.step()` |
| 8 | Cộng dồn và chuyển trạng thái | `total_loss += loss.item()`, `total_reward += r`, `obs = obs'` |
| 9 | Cuối episode | Giảm `ε = max(0.01, ε · 0.99)`; lưu reward và loss trung bình (`total_loss / max(steps, 1)`) |
| 10 | Vẽ biểu đồ | `plot_learning_curve(rewards, ...)`, `plot_error_curve(losses, ...)` |

## 3. Công thức

```
y = r                              nếu done
  = r + γ · max_a' Q_θ(s', a')     nếu chưa kết thúc

L(θ) = ( y − Q_θ(s, a) )²
θ ← θ − η · ∇_θ L(θ)
```

- Target `y` được tính dưới `torch.no_grad()` để không lan gradient vào chính target.
- Chỉ Q-value của action đã chọn `Q_θ(s, a)` nhận gradient trong bước cập nhật này.
- Script hiện tại dùng `done = terminated or truncated`; lý thuyết nên phân biệt `terminated`
  (không bootstrap) và `truncated` (vẫn bootstrap).

## 4. Mã giả

```
function train_qnetwork(episodes, gamma, lr, epsilon_start, epsilon_min,
                        epsilon_decay, seed):
    env = make CartPole-v1
    net = QNetwork(4, n_actions=2, hidden=64)
    optimizer = Adam(net.parameters(), lr)
    epsilon = epsilon_start
    rewards, losses = [], []

    for episode in 1..episodes:
        obs = env.reset(seed=seed+episode)
        total_reward = 0; total_loss = 0; steps = 0; done = False

        while not done:
            with prob epsilon: a = random action
            else: a = argmax(net(obs))

            obs', r, terminated, truncated = env.step(a)
            done = terminated or truncated

            q = net(obs)[0, a]
            with no_grad:
                target = r if done else r + gamma * max(net(obs'))
            loss = MSE(q, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item(); total_reward += r; steps += 1
            obs = obs'

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards.append(total_reward)
        losses.append(total_loss / max(steps, 1))

    return net, rewards, losses
```

## 5. Sơ đồ luồng

```mermaid
flowchart LR
A[state s] --> B[Q-network Q_theta]
B --> C["epsilon-greedy -> action a"]
C --> D[env.step: r, s', done]
D --> E["buffer/transition (s,a,r,s',done)"]
E --> F["target y = r + gamma max Q_theta(s') (no grad)"]
B --> G["Q_theta(s,a)"]
F --> H["MSE loss = (y - Q_theta(s,a))^2"]
G --> H
H --> I[backprop + Adam update]
I --> B
```

## 6. Chạy và kết quả

```bash
# Kiem tra forward pass: input (1,4) -> output (1,2)
python -m src.function_approximation.q_network

# Huan luyen Q-network
python -m src.function_approximation.train_qnetwork --episodes 300 --lr 1e-3 --seed 42
```

- Kiến trúc: `Linear(4→64) → ReLU → Linear(64→64) → ReLU → Linear(64→2)`.
- Lưu `results/plots/qnetwork_reward.png` và `results/plots/qnetwork_loss.png`.
- In reward trung bình 50 episode cuối.
- Hyperparameters mặc định: `episodes=300`, `gamma=0.99`, `lr=1e-3`, `epsilon_start=1.0`,
  `epsilon_min=0.01`, `epsilon_decay=0.99`, `seed=42`.

## 7. Kết quả cần đạt được
- Forward pass trả đúng shape `(batch, n_actions)` = `(1, 2)` cho CartPole.
- Reward có xu hướng tăng theo episode; loss có xu hướng giảm (có thể dao động do chưa dùng
  replay buffer/target network).
- Giải thích được vì sao Q-network cần thiết cho state liên tục và vì sao huấn luyện trực tuyến
  kém ổn định hơn khi có replay + target network (Lab 4).
