import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from arena import FALL_DEPTH, AntArena

IDLE = np.zeros(8, dtype=np.float32)


def put(env, x, y, z=0.75):
    env.data.qpos[:3] = x, y, z
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)


def run_until_done(env, limit=200):
    for _ in range(limit):
        _, reward, terminated, _, info = env.step(IDLE)
        if terminated:
            return reward, info["episode_result"]
    return None


def test_follows_the_gymnasium_interface():
    check_env(AntArena(), skip_render_check=True)


@pytest.mark.parametrize("x,y", [(9, 0), (-9, 0), (0, 9), (0, -9), (500, 0)])
def test_ant_falls_past_every_edge(x, y):
    env = AntArena()
    env.reset(seed=0)
    put(env, x, y)
    reward, result = run_until_done(env)
    assert result["fell"]
    assert env.data.qpos[2] < -FALL_DEPTH
    assert reward < -env.settings["fall"] + 1


@pytest.mark.parametrize("legs", [0.6, 1.0, 1.6])
def test_ant_stands_on_the_platform(legs):
    env = AntArena({"leg_length": legs})
    env.reset(seed=0)
    put(env, 6, 6)
    assert run_until_done(env, 100) is None
    assert env.data.qpos[2] > 0.2


def test_reaching_a_target_pays_and_moves_it():
    env = AntArena()
    env.reset(seed=0)
    env.place_target(env.position)
    old = env.target
    _, reward, *_ = env.step(IDLE)
    assert reward > 9
    assert env.targets_reached == 1
    assert np.linalg.norm(env.target - old) > 1


def test_targets_cannot_be_placed_in_the_void():
    env = AntArena()
    env.place_target([100, -100])
    assert np.abs(env.target).max() < env.half_size


def test_body_and_platform_change_at_the_next_reset():
    env = AntArena()
    env.reset(seed=0)
    env.configure({"arena_size": 20, "leg_length": 1.5, "gravity": 1.6})
    assert env.model.opt.gravity[2] == -1.6
    assert env.half_size == 7
    env.reset()
    assert env.half_size == 10
    assert env.model.opt.gravity[2] == -1.6
