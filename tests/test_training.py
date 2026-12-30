import subprocess
import sys
from pathlib import Path

import numpy as np

from common import make_env, snapshot_step, snapshots

ROOT = Path(__file__).parent.parent


def test_environment_shapes():
    env = make_env()
    obs, _ = env.reset(seed=0)
    assert obs.shape == (27,)
    assert env.action_space.shape == (8,)
    _, _, _, _, info = env.step(np.zeros(8, dtype=np.float32))
    assert "x_velocity" in info
    env.close()


def test_snapshots_are_ordered_and_ignore_partial_writes(tmp_path):
    for name in ("step_0000100000", "step_0000050000", "tmp_150000"):
        (tmp_path / "snapshots" / name).mkdir(parents=True)
    assert [snapshot_step(p) for p in snapshots(tmp_path)] == [50_000, 100_000]


def run_training(tmp_path, *extra):
    # Runs a copy of the project so that runs/ is created in the temporary folder.
    for name in ("common.py", "train.py"):
        (tmp_path / name).write_text((ROOT / name).read_text())
    command = [sys.executable, "train.py", "--envs", "2", "--steps", "4096", *extra]
    return subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=180)


def test_train_then_resume(tmp_path):
    first = run_training(tmp_path)
    assert first.returncode == 0, first.stderr
    run_dir = tmp_path / "runs" / "ant"
    before = snapshot_step(snapshots(run_dir)[-1])

    refused = run_training(tmp_path)
    assert refused.returncode != 0
    assert "already exists" in refused.stderr

    resumed = run_training(tmp_path, "--resume")
    assert resumed.returncode == 0, resumed.stderr
    assert snapshot_step(snapshots(run_dir)[-1]) > before
