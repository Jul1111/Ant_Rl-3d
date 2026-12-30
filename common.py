"""Settings and helpers shared by train.py and watch.py."""

from pathlib import Path

import gymnasium as gym
import mujoco

RUNS_DIR = Path(__file__).parent / "runs"

# Reward = forward speed + staying upright - energy used - hard impacts.
# Change these values, retrain, and see how the gait changes.
ENV_KWARGS = dict(
    forward_reward_weight=1.0,
    healthy_reward=1.0,
    ctrl_cost_weight=0.5,
    contact_cost_weight=5e-4,
    # Drops 78 contact-force values: 27 observations instead of 105, faster to learn.
    include_cfrc_ext_in_observation=False,
)

# The camera follows the ant's body instead of staying at the start line.
CAMERA = dict(
    type=mujoco.mjtCamera.mjCAMERA_TRACKING, trackbodyid=1, distance=6.0, elevation=-25.0
)


def make_env(**kwargs) -> gym.Env:
    return gym.make("Ant-v5", default_camera_config=CAMERA, **ENV_KWARGS, **kwargs)


def snapshots(run_dir: Path) -> list[Path]:
    """Complete snapshots of a run, oldest first."""
    return sorted((run_dir / "snapshots").glob("step_*"))


def snapshot_step(path: Path) -> int:
    return int(path.name.removeprefix("step_"))
