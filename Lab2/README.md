# Lab 2: Q-learning và SARSA trên FrozenLake

Trạng thái: bản khung. Hàm chưa cài đặt sẽ báo NotImplementedError.

```
config/     tham số chung
core/       môi trường, vẽ biểu đồ, chỉ số
src/        policies, q_learning, sarsa, evaluate, experiments
phases/     lý thuyết, thuật toán, câu hỏi (qa.md)
notebooks/  trình bày trên lớp, 1 notebook mỗi phase
results/    kết quả thực nghiệm
reports/    báo cáo
tests/      kiểm thử
```

Thứ tự làm: env_factory → policies → q_learning → sarsa → evaluate → metrics, plotting → experiments → notebooks → báo cáo.

Cài đặt: `pip install -r requirements.txt`
