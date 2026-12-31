import mujoco
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import common
from arena import AntArena
from brain import Brain
from courses import COURSES, EVERY, PILLAR_RADIUS
from evaluate import score
from settings import DEFAULTS

IDLE = np.zeros(8, dtype=np.float32)


@pytest.mark.parametrize("width", [8, 14, 24])
@pytest.mark.parametrize("course", COURSES)
def test_every_course_is_playable_at_every_size(course, width):
    env = AntArena({"arena_size": width}, course)
    for seed in range(5):
        observation, _ = env.reset(seed=seed)
        assert observation.shape == (33,) and np.isfinite(observation).all()
        assert (np.abs(env.ant.target) < env.world.half_size).all()
        for _ in range(20):
            _, _, terminated, _, _ = env.step(IDLE)
        assert not terminated and not env.ant.off_platform


@pytest.mark.parametrize("course", COURSES)
def test_every_course_has_edges_to_fall_from(course):
    env = AntArena(course=course)
    env.reset(seed=0)
    env.ant.qpos[:3] = 0, env.world.half_size[1] + 2, 0.75
    for _ in range(100):
        _, _, terminated, _, info = env.step(IDLE)
        if terminated:
            break
    assert info["episode_result"]["fell"]


@pytest.mark.parametrize("course,grip", [("open", 1.0), ("ice", 0.25)])
def test_the_ground_decides_how_slippery_it_is(course, grip):
    env = AntArena(course=course)
    env.reset(seed=0)
    grips = []
    for _ in range(40):
        env.step(IDLE)
        grips.extend(env.world.data.contact.friction[:, 0])
    assert grips and grips == pytest.approx([grip] * len(grips))


def test_pillars_are_solid_and_seen_from_afar():
    env = AntArena(course="pillars")
    env.reset(seed=0)
    pillar = env.world.layout.pillars[0]
    env.ant.qpos[:2] = pillar - [PILLAR_RADIUS + 1.5, 0]
    env.ant.qpos[3:7] = 1, 0, 0, 0  # facing the pillar
    assert env.ant.observe()[-4] * 3 == pytest.approx(1.5)
    env.ant.qpos[:3] = *pillar, 0.75
    mujoco.mj_forward(env.world.model, env.world.data)
    assert env.world.data.ncon > 0


def test_moving_target_moves_and_stays_on_the_platform():
    env = AntArena(course="chase")
    env.reset(seed=0)
    start = env.ant.target
    for _ in range(400):
        env.ant.move_target()
        assert (np.abs(env.ant.target) <= env.world.half_size - 1).all()
    assert not np.allclose(env.ant.target, start)


def test_training_on_every_course_visits_them_all_and_repeats_with_the_seed():
    def visit():
        env = AntArena(course=EVERY)
        visited = []
        for i in range(60):
            observation, _ = env.reset(seed=3 if i == 0 else None)
            visited.append(env.world.course)
            assert not env.world.needs_rebuild
            assert env.observation_space.contains(observation)
        return visited

    visited = visit()
    assert set(visited) == set(COURSES)
    assert visited == visit()


@pytest.fixture
def trained(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RUNS_DIR", tmp_path)
    folder = common.create_run("first", "open", DEFAULTS) / "snapshots" / "step_0000500000"
    env = VecNormalize(DummyVecEnv([AntArena]))
    PPO("MlpPolicy", env, device="cpu").save(folder / "model.zip")
    env.save(str(folder / "normalize.pkl"))
    return folder


def test_a_copy_keeps_what_was_learned_and_starts_counting_from_zero(trained):
    copy = common.create_run("second", "ice", DEFAULTS, parent="first")
    assert common.run_info(copy) == {"course": "ice", "parent": "first", "parent_step": 500_000}
    [snapshot] = common.snapshots(copy)
    assert common.snapshot_step(snapshot) == 0
    seen = np.random.default_rng(0).normal(size=(4, 33))
    np.testing.assert_array_equal(Brain(snapshot).act(seen), Brain(trained).act(seen))
    with pytest.raises(ValueError, match="already exists"):
        common.create_run("second", "open", DEFAULTS)


def test_a_copy_can_be_taken_from_an_earlier_moment(trained):
    folder = trained.with_name("step_0000900000")
    env = VecNormalize(DummyVecEnv([AntArena]))
    PPO("MlpPolicy", env, seed=5, device="cpu").save(folder / "model.zip")
    env.save(str(folder / "normalize.pkl"))
    seen = np.random.default_rng(0).normal(size=(4, 33))
    for step, original in ((500_000, trained), (None, folder)):
        copy = common.create_run(f"copy-{step}", "beam", DEFAULTS, "first", step)
        [snapshot] = common.snapshots(copy)
        np.testing.assert_array_equal(Brain(snapshot).act(seen), Brain(original).act(seen))
        assert common.run_info(copy)["parent_step"] == common.snapshot_step(original)


def test_runs_made_before_courses_are_open_platform(tmp_path):
    assert common.run_info(tmp_path) == {"course": "open", "parent": None, "parent_step": None}


def test_scores_are_repeatable(trained):
    brain = Brain(trained)
    first = score(brain, "beam", DEFAULTS, episodes=2)
    assert first == score(brain, "beam", DEFAULTS, episodes=2)
    assert set(first) == {"targets", "falls", "flips"}
