# SARSA cho bài toán FrozenLake

Tài liệu này giải thích chi tiết phần SARSA trong Lab 2. Nội dung được viết dựa trên code hiện có, không mô tả một bản cài đặt khác với dự án.

## 1. Vị trí và mục đích các file

SARSA được cài đặt qua hai API đồng bộ:

| File | Vai trò |
|---|---|
| `src/agents/sarsa.py` | Cài đặt chạy được: tạo môi trường, huấn luyện, lưu Q-table, vẽ learning curve và đánh giá CLI |
| `src/sarsa.py` | API chung/gọi lại: giữ cùng signature và chuyển `train_sarsa` sang cài đặt trong `src/agents/sarsa.py` |
| `src/policies.py` | Định nghĩa `epsilon_greedy` và `decay_epsilon` |
| `src/evaluate.py` | Đánh giá policy greedy không khám phá và không sửa Q-table |
| `src/utils/plotting.py` | Vẽ learning curve riêng cho SARSA |
| `notebooks/02_sarsa.ipynb` | Notebook chạy toàn bộ quy trình SARSA |
| `tests/test_sarsa.py` | Kiểm tra API, số lượng episode, kích thước Q-table, tái sử dụng action và CLI evaluation |

Entry point được chạy bằng:

```bash
python -m src.agents.sarsa --episodes 5000 --is-slippery true --epsilon-decay 0.999
```

Trong khi notebook hoặc code Python có thể gọi:

```python
from src.sarsa import train_sarsa

q_table, rewards = train_sarsa(
    episodes=5000,
    alpha=0.1,
    gamma=0.99,
    epsilon_start=1.0,
    epsilon_min=0.01,
    epsilon_decay=0.999,
    is_slippery=True,
    seed=42,
)
```

Có thể gọi trực tiếp `from src.agents.sarsa import train_sarsa` vì hai API hiện có cùng signature và cùng kết quả cho các tham số giống nhau.

## 2. SARSA là gì

SARSA là thuật toán temporal-difference control theo hướng on-policy. Tên SARSA lấy từ bộ dữ liệu:

```text
(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})
```

Vì mỗi cập nhật cần cả:

- trạng thái hiện tại `S_t`;
- action hiện tại `A_t`;
- reward nhận được `R_{t+1}`;
- trạng thái tiếp theo `S_{t+1}`;
- action tiếp theo `A_{t+1}` đã được chọn theo policy hiện tại.

Công thức căn bản:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t)
+ \alpha
\left[
R_{t+1} + \gamma Q(S_{t+1},A_{t+1}) - Q(S_t,A_t)
\right]
$$

Trong code được viết theo tên biến:

```python
td_target = reward + gamma * q_table[next_state, next_action]
q_table[state, action] += alpha * (td_target - q_table[state, action])
```

Trong FrozenLake:

- `state` là một số từ 0 đến 15 trên map 4x4.
- `action` có 4 giá trị: 0 = left, 1 = down, 2 = right, 3 = up.
- `reward` thường là 1 khi đi đến Goal và 0 trong các trường hợp khác.
- `is_slippery=True` có thể làm action thực hiện khác với action dự kiến.

## 3. Khác với Q-learning

Giả sử đang ở `next_state`. Q-learning dùng action tốt nhất giả định:

$$
Q(S,A) \leftarrow Q(S,A)
+ \alpha
\left[
R + \gamma\max_{a'}Q(S',a') - Q(S,A)
\right]
$$

SARSA dùng action thực sự đã chọn theo epsilon-greedy:

$$
Q(S,A) \leftarrow Q(S,A)
+ \alpha
\left[
R + \gamma Q(S',a') - Q(S,A)
\right]
$$

Do `a'` có thể là action ngẫu nhiên do epsilon-greedy, SARSA đánh giá đúng policy epsilon-greedy đang hoạt động, bao gồm cả phần khám phá của policy đó. Đây là lý do SARSA được gọi là on-policy.

## 4. Khởi tạo môi trường và Q-table

Phần đầu của `train_sarsa`:

```python
env = gym.make("FrozenLake-v1", is_slippery=is_slippery)
n_states = env.observation_space.n
n_actions = env.action_space.n
q_table = np.zeros((n_states, n_actions))
rng = np.random.default_rng(seed)
```

### Môi trường

`gym.make("FrozenLake-v1", is_slippery=is_slippery)` tạo môi trường 4x4 mặc định.

- `is_slippery=False`: action có thể đi đúng hướng đã chọn.
- `is_slippery=True`: môi trường có thể trượt sang hướng khác.

### Q-table

Kích thước:

```text
(so_trang_thai, so_action) = (16, 4)
```

Ví dụ:

```text
q_table[state, action]
```

là giá trị ước lượng khi ở trạng thái `state` và thực hiện `action`.

Tất cả giá trị ban đầu bằng 0 nghĩa là agent chưa biết action nào tốt hơn.

### Seed

`np.random.default_rng(seed)` tạo bộ sinh ngẫu nhiên riêng cho epsilon-greedy.

Mỗi episode reset môi trường với seed:

```python
state, info = env.reset(seed=seed + episode)
```

Điều này giúp việc reset và các episode có thể lặp lại có kiểm soát.

## 5. Epsilon-greedy

Hàm trong `src/policies.py`:

```python
def epsilon_greedy(q_table, state, epsilon, rng):
    if rng.random() < epsilon:
        return rng.integers(q_table.shape[1])

    q_values = q_table[state]
    best_actions = np.flatnonzero(q_values == np.max(q_values))
    return rng.choice(best_actions)
```

### Khi epsilon lớn

Với `epsilon=1.0`, điều kiện `rng.random() < 1.0` luôn đúng nên agent chọn action ngẫu nhiên.

### Khi epsilon nhỏ

Với `epsilon=0.0`, agent không exploration và lấy tất cả action có Q-value lớn nhất.

Nếu nhiều action cùng giá trị lớn nhất:

```python
best_actions = np.flatnonzero(q_values == np.max(q_values))
```

Hàm lấy danh sách các action đồng điểm rồi chọn ngẫu nhiên trong danh sách. Policy không mặc định luôn chọn action 0.

### Giảm epsilon

Sau mỗi episode:

```python
epsilon = max(epsilon_min, epsilon * epsilon_decay)
```

`epsilon_start=1.0` thường bắt đầu với hoàn toàn khám phá.

`epsilon_min=0.01` ngăn epsilon giảm đến 0 tuyệt đối.

Ví dụ với `epsilon=1.0`:

| epsilon_decay | Giảm epsilon |
|---|---|
| `0.99` | giảm nhanh hơn |
| `0.999` | giảm ở mức cân bằng mặc định |
| `0.9999` | giảm rất chậm, giữ khả năng khám phá lâu hơn |

## 6. Luồng một episode

Dòng đầu episode:

```python
epsilon = 1.0

for episode in range(episodes):
    state, info = env.reset(seed=seed + episode)
    action = epsilon_greedy(q_table, state, epsilon, rng)
    total_reward = 0.0
    done = False
```

SARSA chọn action `action` ở đầu episode trước khi vào vòng lặp.

Trong mỗi bước:

```python
next_state, reward, terminated, truncated, info = env.step(action)
done = terminated or truncated
```

Gymnasium trả về:

- `next_state`: state sau step;
- `reward`: reward của step;
- `terminated`: episode kết thúc vì đến Goal hoặc rơi vào lỗ;
- `truncated`: episode bị giới hạn bởi time limit/luật ngoài;
- `done`: kết hợp `terminated or truncated`.

## 7. Cấu trúc hai hàm action trong SARSA

SARSA cần hai action:

```text
a  = action tại state hiện tại
a' = action tại next_state sẽ thực hiện tiếp
```

Trong code:

```python
action = epsilon_greedy(q_table, state, epsilon, rng)

while not done:
    next_state, reward, terminated, truncated, info = env.step(action)

    if terminated:
        td_target = reward
    else:
        next_action = epsilon_greedy(
            q_table,
            next_state,
            epsilon,
            rng,
        )
        td_target = reward + gamma * q_table[next_state, next_action]

    q_table[state, action] += alpha * (
        td_target - q_table[state, action]
    )
```

### Nếu episode terminated

Đây có thể là đến Goal hoặc rơi vào Hole.

Không có action tiếp theo nào nên:

```python
td_target = reward
```

Không bootstrap bằng `Q(next_state, next_action)`.

### Nếu episode chưa terminated

Chọn `next_action` trước khi cập nhật:

```python
next_action = epsilon_greedy(
    q_table,
    next_state,
    epsilon,
    rng,
)
```

Sau đó tính:

```python
td_target = reward + gamma * q_table[next_state, next_action]
```

Trong trường hợp `truncated=True` nhưng `terminated=False`, code hiện tại vẫn chọn `next_action` và bootstrap. Đây là cách code hiện tại xử lý FrozenLake sau khi ghép `done = terminated or truncated`.

## 8. Cập nhật và tái sử dụng action

Công thức update:

$$
\delta = r + \gamma Q(s',a') - Q(s,a)
$$

$$
Q(s,a) \leftarrow Q(s,a) + \alpha\delta
$$

Trong code:

```python
td_error = td_target - q_table[state, action]
q_table[state, action] += alpha * td_error
```

Sau khi update:

```python
total_reward += reward

if not done:
    state, action = next_state, next_action
```

Ba điểm quan trọng:

1. `state` trở thành `next_state`.
2. `action` trở thành `next_action`.
3. Không gọi lại epsilon-greedy ở đầu vòng lặp tiếp theo.

Đây là lỗi sai nếu một người viết:

```python
action = epsilon_greedy(q_table, next_state, epsilon, rng)
```

lại ở mỗi vòng sau khi đã chọn `next_action` trước khi update. Khi đó action được chọn hai lần và có thể không đúng giá trị đã dùng để tính target.

## 9. Kết thúc episode và ghi reward

Sau khi thoát khỏi while:

```python
epsilon = max(epsilon_min, epsilon * epsilon_decay)
rewards_per_episode.append(total_reward)
```

`rewards_per_episode` gồm một giá trị tổng reward cho mỗi episode.

Nếu episode đến Goal:

- reward tại step cuối thường là 1;
- episode reward là 1.

Nếu rơi vào Hole hoặc hết episode mà không đến Goal:

- reward thường là 0;
- episode reward là 0.

Hiện mô hình FrozenLake Gymnasium trả về reward tối đa là 1.

## 10. Kiểm tra ngẫu nhiên và is_slippery

Khi `is_slippery=True`, `env.step(action)` có thể không tạo ra hướng như action yêu cầu.

Ví dụ action dự kiến là "Right" nhưng môi trường có thể trượt về "Down". Kết quả sẽ ảnh hưởng đến:

- `next_state`;
- reward;
- `terminated`;
- `next_action`;
- Q-table được cập nhật.

Do môi trường ngẫu nhiên và seed reset, nên chạy nhiều seed nếu muốn kết luận trên Lab 2. Một seed duy nhất có thể phản ánh nhiều sự ngẫu nhiên.

## 11. Hai API SARSA đồng bộ

`src/agents/sarsa.py` là cài đặt thực tế.

`src/sarsa.py` hiện là wrapper:

```python
from src.agents.sarsa import train_sarsa as _train_sarsa


def train_sarsa(...):
    return _train_sarsa(...)
```

Wrapper giữ cùng:

- tên hàm;
- tất cả tham số;
- giá trị mặc định;
- giá trị trả về.

Do đó, hai câu sau tải về cùng một implementation:

```python
from src.agents.sarsa import train_sarsa
```

```python
from src.sarsa import train_sarsa
```

Test `test_shared_sarsa_api_matches_agent` kiểm tra hai API cho cùng Q-table và cùng danh sách reward với chung tham số.

## 12. CLI SARSA

`main()` của `src/agents/sarsa.py` định nghĩa các option:

| Option | Mặc định | Ý nghĩa |
|---|---:|---|
| `--episodes` | `5000` | Số episode huấn luyện |
| `--alpha` | `0.1` | Learning rate |
| `--gamma` | `0.99` | Discount factor |
| `--epsilon-decay` | `0.999` | Hệ số giảm epsilon |
| `--is-slippery` | `false` | Bật/tắt tính trơn |
| `--seed` | `42` | Seed reset và random action |

Hàm CLI không hiển thị `epsilon_start` và `epsilon_min` qua command line vì `train_sarsa` mặc định:

```text
epsilon_start = 1.0
epsilon_min = 0.01
```

Nếu muốn thay đổi `epsilon_start` hoặc `epsilon_min`, hiện tại cần gọi `train_sarsa` trong Python thay vì CLI.

## 13. Output sau huấn luyện

Sau khi huấn luyện:

```python
np.save("results/data/sarsa_qtable.npy", q_table)
plot_learning_curve(
    rewards,
    "SARSA - FrozenLake",
    "results/plots/sarsa_curve.png",
)
```

Hai output:

- `results/data/sarsa_qtable.npy`: Q-table đã học;
- `results/plots/sarsa_curve.png`: reward theo episode và trung bình trượt 100.

CLI cũng in:

```text
Win rate over last 100 episodes
```

Giá trị này có được bằng:

```python
np.mean(rewards[-100:])
```

Nó đo tỷ lệ episode thắng trong 100 episode training cuối, không phải kết quả evaluation policy riêng.

## 14. Evaluation policy

Sau huấn luyện, CLI gọi:

```python
win_rate, mean_reward, mean_steps = evaluate_policy(
    q_table,
    episodes=1000,
    is_slippery=args.is_slippery,
    seed=args.seed + args.episodes,
)
```

Trong `evaluate_policy`:

```python
q_values = q_table[state]
best_actions = np.flatnonzero(q_values == np.max(q_values))
action = rng.choice(best_actions)
```

Policy này không dùng epsilon-greedy vì epsilon đã được loại bỏ.

Không có lệnh khám phá ngẫu nhiên trong evaluation.

Mỗi bước luôn chọn một trong các action có Q-value lớn nhất hiện tại.

Evaluation trả về ba giá trị:

| Giá trị | Ý nghĩa |
|---|---|
| `win_rate` | Tỷ lệ episode có reward > 0 |
| `mean_reward` | Reward trung bình mỗi episode |
| `mean_steps` | Số bước trung bình mỗi episode |

Evaluation không thay đổi Q-table. Test `test_evaluation_does_not_change_q_table` kiểm tra điều này.

## 15. Notebook 02

Notebook `notebooks/02_sarsa.ipynb` có các nhóm nội dung:

1. Thiết lập đường dẫn dự án.
2. Đọc lý thuyết Phase 2.
3. Đọc `algorithm.md`.
4. Gọi `src.sarsa.train_sarsa`.
5. Vẽ learning curve.
6. Hiện Q-table và policy heatmap.
7. Gọi `evaluate_policy`.
8. Viết nhận xét từ số liệu chạy.

Tham số notebook hiện cạnh nhau:

```python
EPISODES = 3000
IS_SLIPPERY = True
SEED = 42
```

Có thể thay:

- `EPISODES` để tăng/giảm số episode;
- `IS_SLIPPERY` để so sánh hai lối chạy;
- `EPSILON_DECAY` để thay phần suy giảm epsilon;
- `SEED` để lặp lại hoặc thay seed.

## 16. Test SARSA

`tests/test_sarsa.py` gồm các test sau:

### test_q_table_shape

Kiểm tra:

- Q-table shape `(16, 4)`;
- số lượng rewards bằng episodes.

### test_shared_sarsa_api_matches_agent

Chạy cùng tham số qua:

- `src.agents.sarsa.train_sarsa`;
- `src.sarsa.train_sarsa`.

Kiểm tra:

- hai Q-table bằng nhau;
- hai danh sách reward bằng nhau.

### test_next_action_is_reused

Dùng fake environment và fake epsilon-greedy:

- state 0 chọn action 1;
- state 1 chọn action 2;
- action 2 được đưa vào vòng tiếp theo;
- Q-value tại `(1, 2)` được update với terminal reward.

Test này ngăn lỗi sai:

```text
chọn lại action mới mà không dùng action đã chọn trước update
```

### test_main_evaluates_trained_policy

Mock:

- `train_sarsa`;
- `evaluate_policy`;
- `np.save`;
- `plot_learning_curve`.

Sau đó kiểm tra CLI truyền đúng:

```text
episodes=1000
is_slippery=True
seed=args.seed + args.episodes
```

Từ file test, seed 10 với episodes 3 cho seed evaluation 13.

## 17. Lỗi thường gặp

### Lỗi 1: dùng max thay vì Q(s', a')

Sai nếu update là:

```python
td_target = reward + gamma * np.max(q_table[next_state])
```

Khi đó code thành Q-learning, không còn đúng SARSA.

### Lỗi 2: chọn lại action mới sau khi step

Sai nếu action được chọn lại ở mỗi vòng mà không dùng action đã chọn trước update.

SARSA dùng dữ liệu:

```text
(s, a, r, s', a')
```

rồi mới update và gán `s, a = s', a'`.

### Lỗi 3: bootstrap tại terminal

Nếu `terminated=True`, các cập nhật phải dùng:

```python
td_target = reward
```

Nếu tiếp tục dùng `gamma * Q[next_state, next_action]`, luồng giá trị từ terminal state sẽ không đúng.

### Lỗi 4: epsilon chưa giảm sau episode

Epsilon phải giảm sau khi episode kết thúc:

```python
epsilon = max(epsilon_min, epsilon * epsilon_decay)
```

Nếu giảm mỗi bước thay vì mỗi episode, epsilon giảm nhanh hơn ý định và có thể làm thay đổi kết quả.

### Lỗi 5: nhầm epsilon và epsilon_decay

Epsilon là xác suất khám phá hiện tại.

Decay là hệ số nhân để giảm epsilon sau mỗi episode.

Hai giá trị này có ý nghĩa khác nhau:

```text
epsilon=0.1
epsilon_decay=0.999
```

`epsilon_decay` mới làm epsilon hiện tại giảm dần theo thời gian.

### Lỗi 6: đánh giá bằng policy khám phá

Evaluation phải chọn greedy:

```python
np.argmax(q_table[state])
```

hoặc lấy tất cả action đồng điểm rồi chọn ngẫu nhiên trong các action đồng điểm. Evaluation không nên để epsilon cao.

## 18. Bản in debug nhỏ

Để kiểm tra một bước SARSA:

```python
print("state:", state)
print("action:", action)
print("next_state:", next_state)
print("next_action:", next_action)
print("reward:", reward)
print("td_target:", td_target)
print("old Q:", q_table[state, action])
print("new Q:", q_table[state, action])
```

Khi debug terminal, lưu ý `next_action` không tồn tại nếu `terminated=True` trong code hiện tại.

## 19. SARSA trên map 4x4

Với map 4x4:

- bắt đầu thường tại state 0;
- Goal tại state 15;
- Hole tại các state 5, 7, 11 và 12;
- 4 action:
  - 0 = left;
  - 1 = down;
  - 2 = right;
  - 3 = up.

Q-table có 16 hàng và 4 cột.

Policy có thể được hiện bằng:

```text
Left = <
Down = v
Right = >
Up = ^
```

Vì map slippery, policy greedy học được có thể không luôn chính xác là đường đi ngắn nhất vì action thực tế có thể trượt.

## 20. Yêu cầu thực hành cuối Lab 2

Phần SARSA nên có đủ:

- Q-table kích thước `|S| x |A|`.
- epsilon-greedy với exploration/exploitation.
- episode reset.
- chọn `a` ở đầu episode.
- thực hiện `a` và nhận `r, s', done`.
- chọn `a'` từ `s'` trước khi update.
- target dùng `r + gamma * Q(s', a')`.
- target terminal bằng `r`.
- cập nhật và gán lại `s, a = s', a'`.
- giảm epsilon sau mỗi episode.
- trả Q-table và rewards.
- evaluation greedy.
- learning curve.

Với `is_slippery=True` và `epsilon_decay`, cần giữ các tham số khác giống nhau khi thay đổi một yếu tố để so sánh.