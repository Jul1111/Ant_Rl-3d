"""Train the Ant with PPO. Add --watch to open the live 3D viewer."""

import argparse
import subprocess
import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from common import RUNS_DIR, make_env, snapshot_step, snapshots


class SnapshotCallback(BaseCallback):
    """Saves the policy regularly so the viewer can load it, and logs walking speed."""

    def __init__(self, run_dir: Path, every: int):
        super().__init__()
        self.dir = run_dir / "snapshots"
        self.every = every
        self.last_saved = 0

    def _on_training_start(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.save()

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            self.logger.record_mean("ant/forward_speed", info["x_velocity"])
        if self.num_timesteps - self.last_saved >= self.every:
            self.save()
        return True

    def _on_training_end(self) -> None:
        self.save()

    def save(self) -> None:
        self.last_saved = self.num_timesteps
        final = self.dir / f"step_{self.num_timesteps:010d}"
        if final.exists():
            return
        # Write under a temporary name, then rename: the viewer never sees half a snapshot.
        tmp = self.dir / f"tmp_{self.num_timesteps}"
        tmp.mkdir(exist_ok=True)
        self.model.save(tmp / "model.zip")
        self.training_env.save(str(tmp / "normalize.pkl"))
        tmp.rename(final)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="ant", help="run name, saved in runs/<name>")
    p.add_argument("--steps", type=int, default=5_000_000, help="steps to train for")
    p.add_argument("--envs", type=int, default=8, help="ants simulated in parallel")
    p.add_argument("--snapshot-every", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from the last snapshot")
    p.add_argument("--watch", action="store_true", help="open the live 3D viewer")
    args = p.parse_args()

    run_dir = RUNS_DIR / args.run
    existing = snapshots(run_dir)
    if existing and not args.resume:
        p.error(f"run '{args.run}' already exists: use --resume, or another --run name")
    if args.resume and not existing:
        p.error(f"run '{args.run}' has no snapshot to resume from")

    venv = make_vec_env(
        make_env, n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv
    )
    if args.resume:
        last = existing[-1]
        print(f"Resuming '{args.run}' at step {snapshot_step(last):,}")
        env = VecNormalize.load(str(last / "normalize.pkl"), venv)
        model = PPO.load(last / "model.zip", env=env, device="cpu")
    else:
        env = VecNormalize(venv, gamma=0.99)
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=max(8192 // args.envs, 1),
            batch_size=256,
            n_epochs=10,
            learning_rate=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            policy_kwargs=dict(net_arch=[256, 256], log_std_init=-0.5),
            tensorboard_log=str(run_dir / "tensorboard"),
            seed=args.seed,
            device="cpu",  # faster than the GPU for a network this small
            verbose=1,
        )

    viewer = None
    if args.watch:
        watch = Path(__file__).with_name("watch.py")
        viewer = subprocess.Popen([sys.executable, str(watch), "--run", args.run])

    try:
        model.learn(
            args.steps,
            callback=SnapshotCallback(run_dir, args.snapshot_every),
            tb_log_name="ppo",
            reset_num_timesteps=not args.resume,
        )
    except KeyboardInterrupt:
        print("\nStopped. Continue later with --resume.")
    finally:
        if viewer:
            viewer.terminate()
        env.close()


if __name__ == "__main__":
    main()
