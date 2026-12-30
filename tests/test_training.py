import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from brain import Brain
from common import is_training, lock_run, run_folder, run_info, snapshot_step, snapshots

ROOT = Path(__file__).parent.parent


def test_snapshots_are_ordered_and_ignore_partial_writes(tmp_path):
    for name in ("step_0000100000", "step_0000050000", "tmp_150000"):
        (tmp_path / "snapshots" / name).mkdir(parents=True)
    assert [snapshot_step(p) for p in snapshots(tmp_path)] == [50_000, 100_000]


@pytest.mark.parametrize("name", ["", "../x", "a/b", "/tmp", "-x", "a" * 41])
def test_run_names_cannot_leave_the_runs_folder(name):
    with pytest.raises(ValueError):
        run_folder(name)


def test_only_one_trainer_per_run(tmp_path):
    assert not is_training(tmp_path)
    lock = lock_run(tmp_path)
    assert is_training(tmp_path)
    assert lock_run(tmp_path) is None
    lock.close()
    assert not is_training(tmp_path)


def run_training(tmp_path, *extra):
    # Runs a copy of the project so that runs/ is created in the temporary folder.
    for name in ("arena.py", "common.py", "courses.py", "settings.py", "train.py"):
        (tmp_path / name).write_text((ROOT / name).read_text())
    command = [sys.executable, "train.py", "--envs", "2", "--steps", "4096", *extra]
    return subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=180)


def test_train_then_resume(tmp_path):
    first = run_training(tmp_path)
    assert first.returncode == 0, first.stderr
    run_dir = tmp_path / "runs" / "arena"
    before = snapshot_step(snapshots(run_dir)[-1])

    refused = run_training(tmp_path)
    assert refused.returncode != 0
    assert "already exists" in refused.stderr

    resumed = run_training(tmp_path, "--resume")
    assert resumed.returncode == 0, resumed.stderr
    assert snapshot_step(snapshots(run_dir)[-1]) > before


def test_live_network_matches_the_final_snapshot(tmp_path):
    assert run_training(tmp_path).returncode == 0
    run_dir = tmp_path / "runs" / "arena"
    live, saved = Brain.live(run_dir), Brain(snapshots(run_dir)[-1])
    assert live.step == saved.step > 0
    observations = np.random.default_rng(0).normal(size=(5, 33))
    np.testing.assert_allclose(live.act(observations), saved.act(observations), rtol=1e-5)


def test_training_a_copy_on_another_course(tmp_path):
    assert run_training(tmp_path).returncode == 0
    copied = run_training(tmp_path, "--run", "copy", "--copy", "arena", "--course", "beam")
    assert copied.returncode == 0, copied.stderr
    run_dir = tmp_path / "runs" / "copy"
    steps = [snapshot_step(path) for path in snapshots(run_dir)]
    assert run_info(run_dir) == {"course": "beam", "parent": "arena", "parent_step": steps[-1]}
    assert steps[0] == 0 and steps[-1] == snapshot_step(snapshots(tmp_path / "runs/arena")[-1])
