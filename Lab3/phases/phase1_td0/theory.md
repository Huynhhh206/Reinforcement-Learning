# Phase 1: TD(0) và Monte Carlo

TD(0) cập nhật V(s) ngay sau mỗi bước, dùng chính ước lượng V(s') (bootstrapping). Monte Carlo đợi hết episode rồi dùng return thật.

CartPole có state liên tục nên phải rời rạc hoá. Policy giữ cố định (đây là bài toán prediction).
