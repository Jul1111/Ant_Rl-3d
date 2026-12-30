import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from arena import FALL_DEPTH, AntArena

IDLE = np.zeros(8, dtype=np.float32)


def put(env, x, y, z=0.75):
    env.ant.qpos[:3] = x, y, z
    env.ant.qvel[:] = 0
    mujoco.mj_forward(env.world.model, env.world.data)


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
    assert env.ant.qpos[2] < -FALL_DEPTH
    assert reward < -env.world.settings["fall"] + 1


@pytest.mark.parametrize("legs", [0.6, 1.0, 1.6])
def test_ant_stands_on_the_platform(legs):
    env = AntArena({"leg_length": legs})
    env.reset(seed=0)
    put(env, 6, 6)
    assert run_until_done(env, 100) is None
    assert env.ant.qpos[2] > 0.2


def test_reaching_a_target_pays_and_moves_it():
    env = AntArena()
    env.reset(seed=0)
    env.ant.place_target(env.ant.position)
    old = env.ant.target
    _, reward, *_ = env.step(IDLE)
    assert reward > 9
    assert env.ant.targets_reached == 1
    assert np.linalg.norm(env.ant.target - old) > 1


def test_targets_cannot_be_placed_in_the_void():
    env = AntArena()
    env.ant.place_target([100, -100])
    assert (np.abs(env.ant.target) < env.world.half_size).all()


def test_body_and_platform_change_at_the_next_reset():
    env = AntArena()
    env.reset(seed=0)
    env.configure({"arena_size": 20, "leg_length": 1.5, "gravity": 1.6})
    assert env.world.model.opt.gravity[2] == -1.6
    assert (env.world.half_size == 7).all()
    env.reset()
    assert (env.world.half_size == 10).all()
    assert env.world.model.opt.gravity[2] == -1.6


def test_the_ant_sees_the_same_thing_whichever_way_it_faces():
    env = AntArena()
    seen = []
    for heading in np.linspace(-3, 3, 7):
        env.reset(seed=0)
        env.ant.qpos[:3] = 0, 0, 0.75
        env.ant.qpos[3:7] = np.cos(heading / 2), 0, 0, np.sin(heading / 2)
        env.ant.qvel[:2] = np.cos(heading), np.sin(heading)
        env.ant.target = 4 * np.array([np.cos(heading + 1), np.sin(heading + 1)])
        seen.append(env.ant.observe()[:29])  # all but the edges of the square platform
    np.testing.assert_allclose(seen, np.tile(seen[0], (7, 1)), atol=1e-9)


def test_edges_are_measured_along_the_ants_own_directions():
    env = AntArena()  # 14 m wide
    env.reset(seed=0)
    put(env, 5, 0)
    env.ant.qpos[3:7] = np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)  # facing +y
    ahead, left, behind, right = env.ant.observe()[-4:] * 3
    assert [ahead, left, behind] == pytest.approx([3, 3, 3])  # 7, 12 and 7 m, capped at 3
    assert right == pytest.approx(2)


def test_flipping_over_ends_the_episode_and_costs_points():
    env = AntArena()
    env.reset(seed=0)
    put(env, 0, 0)
    env.ant.qpos[3:7] = 0, 1, 0, 0  # on its back
    _, reward, terminated, _, info = env.step(IDLE)
    assert terminated and info["episode_result"]["flipped"]
    assert reward < -env.world.settings["fall"] + 5
