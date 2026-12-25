# Phase 3: Q-function Approximation

Thay bảng Q bằng mạng Qθ(s,a): input 4 chiều, lớp ẩn ReLU, output 2 node (mỗi action một Q). Loss = (r + γ max Qθ(s',a') − Qθ(s,a))².
