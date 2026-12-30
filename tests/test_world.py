import numpy as np
import pytest

from arena import World
from courses import COURSES


@pytest.mark.parametrize("course", COURSES)
def test_each_ant_moves_exactly_as_if_it_were_alone(course):
    alone, crowd = World(course=course), World(course=course, ants=20)
    alone.reset()
    crowd.reset()
    [single], twin = alone.ants, crowd.ants[13]
    # All in the same spot: ants that could touch would push each other away.
    for ant in crowd.ants:
        ant.qpos[:] = single.qpos
        ant.qvel[:] = single.qvel
    rng = np.random.default_rng(0)
    for _ in range(40):
        action = rng.uniform(-1, 1, 8)
        alone.step([action])
        crowd.step(np.tile(action, (20, 1)))
    np.testing.assert_allclose(twin.qpos, single.qpos, atol=1e-3)


def test_restarting_one_ant_leaves_the_others_alone():
    world = World(ants=3)
    world.reset()
    for _ in range(10):
        world.step(np.zeros((3, 8)))
    before = [(ant.qpos.copy(), ant.qvel.copy(), ant.steps) for ant in world.ants]
    world.restart(world.ants[1])
    assert world.ants[1].steps == 0
    for i in (0, 2):
        np.testing.assert_array_equal(world.ants[i].qpos, before[i][0])
        np.testing.assert_array_equal(world.ants[i].qvel, before[i][1])
        assert world.ants[i].steps == before[i][2]


def test_motors_move_their_own_ant():
    world = World(ants=3)
    world.reset()
    joints = world.model.actuator_trnid[:, 0].reshape(3, 8)
    first = world.model.jnt_dofadr[joints]
    assert (first // 14 == [[0], [1], [2]]).all()
    assert (first % 14 == first[0] % 14).all()  # wired in the same order as the first ant
