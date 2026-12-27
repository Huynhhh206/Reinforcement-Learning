# Phase 1: TD(0) và Monte Carlo — Thuật toán

## 1. Mục tiêu
Cài đặt prediction TD(0) và Monte Carlo first-visit dưới cùng policy random cố định trên CartPole
đã rời rạc hoá; đo sai số `|V_TD − V_MC|` theo episode và vẽ biểu đồ.

## 2. Các bước thực hiện

| Bước | Việc làm | Chi tiết |
|---|---|---|
| 1 | Rời rạc hoá state | `state = discretize(obs)` → tuple 4 chỉ số bin, `BINS=(6,6,6,6)` |
| 2 | Khởi tạo bảng giá trị | `V_td = defaultdict(float)`, `V_mc = defaultdict(float)` |
| 3 | Chạy episode theo policy cố định | `action = env.action_space.sample()` (random đều) |
| 4 | TD(0): cập nhật ngay mỗi bước | `target = r` nếu done, ngược lại `r + γ·V_td[s']`; `V_td[s] += α(target − V_td[s])` |
| 5 | Lưu trajectory | Danh sách `(state, reward)` của episode |
| 6 | MC: sau episode tính return ngược | `G = r + γ·G` duyệt ngược; first-visit: chỉ cập nhật lần đầu gặp `s` |
| 7 | Cập nhật MC | `V_mc[s] += α·(G − V_mc[s])` |
| 8 | Đo sai số | `mean(|V_td[s] − V_mc[s]|)` trên các state trong trajectory |
| 9 | Lặp lại cho đến hết số episode | Ghi `errors_per_episode` và vẽ `plot_error_curve` |

## 3. Công thức

```
TD(0):       V(s) ← V(s) + α · [ r + γ · V(s') − V(s) ]        (ngay sau mỗi bước)
MC return:   G_t = r_{t+1} + γ · r_{t+2} + ... + γ^{T−t−1} · r_T
MC update:   V(s) ← V(s) + α · [ G_t − V(s) ]                   (sau episode, first-visit)
Sai số:      error_episode = mean_{s in trajectory} | V_TD(s) − V_MC(s) |
```

Khi `terminated` (hoặc `done`): TD target `= r`, không cộng `γV(s')`.

## 4. Mã giả

```
function td0_vs_montecarlo(episodes, alpha, gamma, seed):
    env = make CartPole-v1
    V_td, V_mc = defaultdict(0), defaultdict(0)
    errors = []

    for episode in 1..episodes:
        obs = env.reset(seed=seed+episode)
        s = discretize(obs)
        trajectory = []
        done = False

        while not done:
            a = random action
            obs', r, terminated, truncated = env.step(a)
            done = terminated or truncated
            s' = discretize(obs')

            # TD(0): cap nhat ngay
            target = r if done else r + gamma * V_td[s']
            V_td[s] += alpha * (target - V_td[s])

            trajectory.append((s, r))
            s = s'

        # Monte Carlo first-visit: tinh return sau episode
        G = 0
        visited = set()
        for (s, r) in reversed(trajectory):
            G = r + gamma * G
            if s not in visited:
                V_mc[s] += alpha * (G - V_mc[s])
                visited.add(s)

        errors.append(mean(|V_td[s] - V_mc[s]| for (s, _) in trajectory))

    return V_td, V_mc, errors
```

## 5. Sơ đồ luồng

```mermaid
flowchart LR
A[obs] --> B[discretize] --> C[chon action random] --> D[r, s', done]
D --> E["TD(0): V(s) ← V(s)+α[r+γV(s')−V(s)]"]
D --> F[luu (s, r) vao trajectory]
E --> G{het episode?}
F --> G
G -->|chua| A
G -->|roi| H["MC: duyet nguoc, G = r+γG"]
H --> I["first-visit: V(s) ← V(s)+α[G−V(s)]"]
I --> J["do sai so |V_TD−V_MC|"]
J --> A
```

## 6. Chạy và kết quả

```bash
python -m src.td_learning.td0 --episodes 500 --alpha 0.1 --gamma 0.99 --seed 42
```

- Lưu biểu đồ sai số: `results/plots/td0_vs_mc_error.png`.
- In số state đã học (`len(V_td)`, `len(V_mc)`) và sai số trung bình 50 episode cuối.
- Hyperparameters mặc định: `episodes=500`, `alpha=0.1`, `gamma=0.99`, `seed=42`.

## 7. Kết quả cần đạt được
- Cả `V_TD` và `V_MC` được cập nhật trên cùng trajectory, có số state học được tương đương.
- Sai số `|V_TD − V_MC|` trung bình giảm dần theo episode và ổn định ở những episode cuối (còn
  dao động nhỏ do policy random và `α` cố định).
- Trả lời được vì sao TD(0) cập nhật online được còn MC phải đợi hết episode.
