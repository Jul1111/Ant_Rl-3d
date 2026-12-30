from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from common import make_env
from watch import load, play


def test_viewer_loads_and_plays_a_snapshot(tmp_path):
    env = VecNormalize(DummyVecEnv([make_env]))
    PPO("MlpPolicy", env, device="cpu").save(tmp_path / "model.zip")
    env.save(str(tmp_path / "normalize.pkl"))

    model, normalize = load(tmp_path, DummyVecEnv([make_env]))
    assert not normalize.training

    survived, _ = play(make_env(), model, normalize, seconds=0.5)
    assert 0 < survived <= 0.5
