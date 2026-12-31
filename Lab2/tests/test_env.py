from core.envs.env_factory import make_frozenlake
def test_frozenlake_4x4_has_16_states():
    env = make_frozenlake(is_slippery=False, map_name="4x4")

    assert env.observation_space.n == 16
    assert env.action_space.n == 4

    env.close()