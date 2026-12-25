"""Plots required by the lab."""


def plot_learning_curve(rewards, title, save_path=None, window=100):
    """
    Ve reward tho + trung binh truot.
    """
    raise NotImplementedError("TODO")


def plot_comparison(curves: dict, title, save_path=None, window=100):
    """
    curves = {ten thuat toan: rewards}. Ve CHUNG 1 bieu do (Bai 2).
    """
    raise NotImplementedError("TODO")


def plot_policy(q_table, map_desc, title, save_path=None):
    """
    Heatmap max Q tung o + mui ten argmax (nhu hinh trong de).
    Action: 0 trai, 1 xuong, 2 phai, 3 len.
    """
    raise NotImplementedError("TODO")
