"""Tao Gymnasium environment theo ten ngan gon dung chung trong repo."""
import gymnasium as gym

ENVIRONMENTS = {
    "cartpole": "CartPole-v1",
    "lunarlander": "LunarLander-v3",
    "bipedalwalker": "BipedalWalker-v3",
}


def make_env(env_key):
    if env_key not in ENVIRONMENTS:
        raise ValueError(f"Environment khong hop le: {env_key}. Chon trong {list(ENVIRONMENTS)}")
    return gym.make(ENVIRONMENTS[env_key])
