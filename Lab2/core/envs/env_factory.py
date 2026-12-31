import gymnasium as gym


def make_frozenlake(is_slippery=False, map_name="4x4"):
    env = gym.make(
        "FrozenLake-v1",
        is_slippery=is_slippery,
        map_name=map_name
    )

    return env