"""Khoi tao va kham pha moi truong FrozenLake-v1.

Vi du:
    python -m src.envs.frozenlake_setup --is-slippery true
"""
import argparse
import gymnasium as gym


def explore_frozenlake(is_slippery=False, map_name="4x4"):
    env = gym.make("FrozenLake-v1", is_slippery=is_slippery, map_name=map_name)
    print("Observation space:", env.observation_space)
    print("Action space:", env.action_space)
    obs, info = env.reset(seed=0)
    print("State ban dau:", obs)
    env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--is-slippery", type=lambda x: x.lower() == "true", default=False)
    parser.add_argument("--map-name", default="4x4", choices=["4x4", "8x8"])
    args = parser.parse_args()
    explore_frozenlake(args.is_slippery, args.map_name)


if __name__ == "__main__":
    main()
