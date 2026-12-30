"""A trained network, ready to drive ants."""

from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from arena import AntArena
from common import snapshot_step, snapshots


class IncompatibleRun(Exception):
    pass


class Brain:
    """A trained network with the observation scaling it was trained with."""

    def __init__(self, snapshot: Path):
        model = PPO.load(snapshot / "model.zip", device="cpu")
        venv = DummyVecEnv([AntArena])
        if model.observation_space.shape != venv.observation_space.shape:
            raise IncompatibleRun(
                "This run was trained on an earlier version of the arena, where the ant "
                "saw things differently. Create a new run to continue"
            )
        self.policy = model.policy
        self.normalize = VecNormalize.load(str(snapshot / "normalize.pkl"), venv)
        self.normalize.training = False
        self.step = snapshot_step(snapshot)

    @classmethod
    def live(cls, run_dir: Path) -> "Brain":
        """The network as of the last update. A snapshot supplies its structure."""
        brain = cls(snapshots(run_dir)[-1])
        data = torch.load(run_dir / "live.pt", weights_only=True)
        brain.policy.load_state_dict(data["policy"])
        brain.normalize.obs_rms.mean = data["mean"].numpy()
        brain.normalize.obs_rms.var = data["var"].numpy()
        brain.step = data["step"]
        return brain

    def act(self, observations: np.ndarray) -> np.ndarray:
        batch = self.normalize.normalize_obs(observations)
        return self.policy.predict(batch, deterministic=True)[0]
