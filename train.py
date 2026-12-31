"""Train the ant with PPO. Settings can be changed while it runs, from the app or by hand."""

import argparse
import json
import os
import signal
from collections import deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

import settings
from arena import AntArena
from common import create_run, lock_run, run_folder, run_info, snapshot_step, snapshots
from courses import TRAINABLE


class TrainingCallback(BaseCallback):
    """Saves snapshots, logs results, and applies runs/<name>/settings.json when it changes."""

    def __init__(self, run_dir: Path, every: int):
        super().__init__()
        self.run_dir = run_dir
        self.every = every
        self.last_saved = 0
        self.stopping = False
        self.applied: dict[str, float] = {}
        self.results = deque(maxlen=100)

    def stop(self, *_) -> None:
        """Ends training after the current step. A second Ctrl-C stops at once."""
        self.stopping = True
        signal.signal(signal.SIGINT, signal.default_int_handler)

    def _on_training_start(self) -> None:
        (self.run_dir / "snapshots").mkdir(parents=True, exist_ok=True)
        self.apply_settings()
        self.save()

    def _on_rollout_start(self) -> None:
        self.apply_settings()
        self.publish()

    def publish(self) -> None:
        """Hands the network to the app after every update, so it can be watched as it learns."""
        scaling = self.training_env.obs_rms
        tmp = self.run_dir / "live.tmp"
        torch.save({
            "step": self.num_timesteps,
            "policy": self.model.policy.state_dict(),
            "mean": torch.from_numpy(scaling.mean.copy()),
            "var": torch.from_numpy(scaling.var.copy()),
        }, tmp)
        os.replace(tmp, self.run_dir / "live.pt")

    def apply_settings(self) -> None:
        wanted = settings.read(self.run_dir / "settings.json")
        if wanted == self.applied:
            return
        self.training_env.env_method("configure", wanted)
        self.model.lr_schedule = lambda _: wanted["learning_rate"]
        self.model.ent_coef = wanted["exploration"]
        self.applied = wanted

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode_result" in info:
                self.results.append(info["episode_result"])
        if self.num_timesteps - self.last_saved >= self.every:
            self.save()
        return not self.stopping

    def _on_rollout_end(self) -> None:
        if not self.results:
            return
        metrics = {
            "targets": float(np.mean([r["targets"] for r in self.results])),
            "falls": float(np.mean([r["fell"] for r in self.results])),
            "flips": float(np.mean([r["flipped"] for r in self.results])),
        }
        for name, value in metrics.items():
            self.logger.record(f"ant/{name}", value)
        with (self.run_dir / "metrics.jsonl").open("a") as file:
            file.write(json.dumps({"step": self.num_timesteps} | metrics) + "\n")

    def _on_training_end(self) -> None:
        self.publish()
        self.save()

    def save(self) -> None:
        self.last_saved = self.num_timesteps
        folder = self.run_dir / "snapshots"
        final = folder / f"step_{self.num_timesteps:010d}"
        if final.exists():
            return
        # Write under a temporary name, then rename: readers never see half a snapshot.
        tmp = folder / f"tmp_{self.num_timesteps}"
        tmp.mkdir(exist_ok=True)
        # The schedule is a local function and is set again at start, so it is not saved.
        self.model.save(tmp / "model.zip", exclude=["lr_schedule"])
        self.training_env.save(str(tmp / "normalize.pkl"))
        tmp.rename(final)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="arena", help="run name, saved in runs/<name>")
    p.add_argument("--steps", type=int, default=10_000_000, help="steps to train for")
    p.add_argument("--envs", type=int, default=8, help="ants simulated in parallel")
    p.add_argument("--snapshot-every", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from the last snapshot")
    p.add_argument("--course", choices=TRAINABLE, default="open",
                   help="for a new run; all = a random course for each episode")
    p.add_argument("--copy", metavar="RUN", help="start a new run from another run's network")
    p.add_argument("--copy-step", type=int, help="copy the network as it was at this step")
    args = p.parse_args()

    try:
        run_dir = run_folder(args.run)
    except ValueError as error:
        p.error(str(error))
    if args.copy:
        try:
            create_run(args.run, args.course, settings.DEFAULTS, args.copy, args.copy_step)
        except ValueError as error:
            p.error(str(error))
        args.resume = True
    existing = snapshots(run_dir)
    if existing and not args.resume:
        p.error(f"run '{args.run}' already exists: use --resume, or another --run name")
    if args.resume and not existing:
        p.error(f"run '{args.run}' has no snapshot to resume from")

    lock = lock_run(run_dir)
    if lock is None:
        p.error(f"run '{args.run}' is already training")
    if not (run_dir / "settings.json").exists():
        settings.write(run_dir / "settings.json", settings.DEFAULTS)
        (run_dir / "run.json").write_text(json.dumps({"course": args.course, "parent": None}))

    # Interrupting an exchange with the simulations would leave both sides waiting forever.
    # So training stops between two steps, and the simulations never receive Ctrl-C: they inherit
    # this block. Here it is lifted again below, and a Ctrl-C sent meanwhile is then handled.
    callback = TrainingCallback(run_dir, args.snapshot_every)
    signal.signal(signal.SIGINT, callback.stop)
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    venv = make_vec_env(
        AntArena, n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
        env_kwargs={"course": run_info(run_dir)["course"]},
    )
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
    if args.resume:
        last = existing[-1]
        print(f"Resuming '{args.run}' at step {snapshot_step(last):,}")
        env = VecNormalize.load(str(last / "normalize.pkl"), venv)
        model = PPO.load(last / "model.zip", env=env, device="cpu")
        model.num_timesteps = snapshot_step(last)  # a copied network starts again from zero
        model.tensorboard_log = str(run_dir / "tensorboard")
        # Without a new seed, every resume would replay the same episodes.
        seed = args.seed + snapshot_step(last)
        set_random_seed(seed)
        env.seed(seed)
    else:
        env = VecNormalize(venv, gamma=0.99)
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=max(8192 // args.envs, 1),
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            policy_kwargs=dict(net_arch=[256, 256], log_std_init=-0.5),
            tensorboard_log=str(run_dir / "tensorboard"),
            seed=args.seed,
            device="cpu",  # faster than the GPU for a network this small
            verbose=1,
        )

    try:
        model.learn(
            args.steps,
            callback=callback,
            tb_log_name="ppo",
            reset_num_timesteps=not args.resume,
        )
        if callback.stopping:
            print("\nStopped. Continue later with --resume.")
        env.close()
    finally:
        lock.close()


if __name__ == "__main__":
    main()
