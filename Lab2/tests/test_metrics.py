from core.utils.metrics import win_rate


def test_win_rate_range():
    rewards = [1, 0, 1, 0, 1, 0]

    result = win_rate(rewards)

    assert 0 <= result <= 1
    assert result == 0.5